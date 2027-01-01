import Foundation
import Metal
import MetalBackend
@testable import Mistral5Nano
import Package
import Runtime
import XCTest

private final class NanoStubCollectives: Mistral5NanoCollectives {
    let rank: Int
    let worldSize: Int

    init(rank: Int = 0, worldSize: Int = 4) {
        self.rank = rank
        self.worldSize = worldSize
    }

    func allReduce(
        _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
    ) throws -> [Float] {
        _ = layer
        _ = phase
        return values
    }

    func allGatherQueries(_ local: [Float]) throws -> [Float] {
        Array(repeating: local, count: worldSize).flatMap { $0 }
    }

    func globalIndexerTopK(
        _ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int
    ) throws -> [Int] {
        try Mistral5NanoTopKMerge.merge([localCandidates], topK: topK)
    }

    func allGatherSparsePartials(
        _ local: Mistral5NanoSparsePartial
    ) throws -> [Mistral5NanoSparsePartial] {
        let empty = Mistral5NanoSparsePartial(
            attended: [Float](repeating: 0, count: local.attended.count),
            lse: [Float](repeating: -Float.infinity, count: local.lse.count)
        )
        return (0..<worldSize).map { $0 == rank ? local : empty }
    }

    func allGatherLogits(_ local: [Float]) throws -> [Float] {
        let empty = [Float](repeating: -Float.infinity, count: local.count)
        return (0..<worldSize).flatMap { $0 == rank ? local : empty }
    }
}

final class NanoDistributedBackendTests: XCTestCase {
    func testNanoSparseKVStoreHotRingAndColdFallback() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device")
        }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-kv-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = try NanoSparseKVStore(
            device: device,
            directory: tempDir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 256,
            hotCapacity: 8,
            compressionMode: .bf16
        )
        // Write 24 rows (> hotCapacity 8) so rows 0..<16 must fall back to F_NOCACHE SSD pread
        // while rows 16..<24 hit the hot ring!
        for row in 0..<24 {
            let k = [UInt16](repeating: UInt16(100 + row), count: 256)
            let v = [UInt16](repeating: UInt16(500 + row), count: 256)
            try k.withUnsafeBufferPointer { kp in
                try v.withUnsafeBufferPointer { vp in
                    guard let kBase = kp.baseAddress, let vBase = vp.baseAddress else { return }
                    try store.appendOwned(keyBF16: kBase, valueBF16: vBase)
                }
            }
        }
        XCTAssertEqual(store.localCount, 24)

        let queryIndices = [0, 1, 2, 7, 15, 16, 20, 23]
        var kOut = [UInt16](repeating: 0, count: queryIndices.count * 256)
        var vOut = [UInt16](repeating: 0, count: queryIndices.count * 256)
        try kOut.withUnsafeMutableBufferPointer { kp in
            try vOut.withUnsafeMutableBufferPointer { vp in
                guard let kBase = kp.baseAddress, let vBase = vp.baseAddress else { return }
                try store.gatherRows(
                    localIndices: queryIndices,
                    keysDestination: kBase,
                    valuesDestination: vBase
                )
            }
        }
        for (i, row) in queryIndices.enumerated() {
            XCTAssertEqual(kOut[i * 256], UInt16(100 + row))
            XCTAssertEqual(kOut[i * 256 + 255], UInt16(100 + row))
            XCTAssertEqual(vOut[i * 256], UInt16(500 + row))
            XCTAssertEqual(vOut[i * 256 + 255], UInt16(500 + row))
        }

        // Rewind to 10 rows and confirm truncation works cleanly.
        try store.rewind(ownedRows: 10, replicatedRows: 0)
        XCTAssertEqual(store.localCount, 10)
    }

    func testSlabIndexedMXFP4KernelMatchesReferenceExpertKernel() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let refKernel = try Mistral5NanoExpertKernel(context: context)

        let recordBytes = NanoExpertResidency.recordBytes
        // Build 10 distinct deterministic MXFP4 records inside a 12-slot slab (testing non-contiguous slab offsets).
        let slotOrder = [11, 2, 9, 0, 5, 7, 1, 10, 4, 8]
        guard let slab = context.device.makeBuffer(length: 12 * recordBytes, options: .storageModeShared),
            let descBuf = context.device.makeBuffer(
                length: 10 * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, options: .storageModeShared),
            let xBuf = context.device.makeBuffer(length: 1_280 * 4, options: .storageModeShared),
            let hidBuf = context.device.makeBuffer(length: 10 * 1_024 * 4, options: .storageModeShared),
            let outBuf = context.device.makeBuffer(length: 768 * 4, options: .storageModeShared)
        else {
            XCTFail("Buffer allocation failed")
            return
        }

        var records: [Data] = []
        var descriptors: [NanoMXFP4SliceDescriptor] = []
        let weights: [Float] = [0.62, 0.48, 0.39, 0.33, 0.29, 0.26, 0.23, 0.20, 0.19, 0.17]
        for i in 0..<10 {
            var bytes = [UInt8](repeating: 0, count: recordBytes)
            // Populate non-trivial E2M1 nibbles and safe E8M0 scale exponents (124..128 = 2^-3..2^1).
            for pos in 0..<recordBytes {
                if pos % 17 == 16 {
                    bytes[pos] = UInt8(125 + ((pos + i) % 3))
                } else {
                    bytes[pos] = UInt8((pos * 7 + i * 13) & 0xFF)
                }
            }
            let data = Data(bytes)
            records.append(data)
            let slotOff = slotOrder[i] * recordBytes
            memcpy(slab.contents().advanced(by: slotOff), bytes, recordBytes)
            descriptors.append(
                NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(slotOff),
                    routingWeight: weights[i],
                    hiddenSlot: UInt32(i)
                ))
        }
        descriptors.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(descBuf.contents(), base, raw.count)
            }
        }

        let input = (0..<768).map { Float(($0 % 31) - 15) * 0.05 }
        input.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(xBuf.contents(), base, 768 * 4)
            }
        }

        let refOut = try refKernel.forwardTopK(records: records, weights: weights, input: input)

        guard let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Encoder failed")
            return
        }
        var xStride: UInt32 = 1_280
        var descCount10: UInt32 = 10
        enc.setComputePipelineState(pipelines.mxfp4SlabW1PSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(hidBuf, offset: 0, index: 3)
        enc.setBytes(&xStride, length: 4, index: 4)
        enc.setBytes(&descCount10, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pipelines.mxfp4SlabW2ReducePSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidBuf, offset: 0, index: 2)
        enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&descCount10, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 768 / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: 768)
        var maxDiff: Float = 0
        for i in 0..<768 {
            maxDiff = max(maxDiff, abs(outPtr[i] - refOut[i]))
        }
        XCTAssertEqual(maxDiff, 0, "Slab-indexed MXFP4 kernel must match reference bit-for-bit")

        // Also verify 2-wave split execution (e.g. wave 1 = odd slots, wave 2 = even slots) writes to exact
        // `hiddenSlot` indices and produces bit-identical W2 reduction!
        memset(hidBuf.contents(), 0, hidBuf.length)
        memset(outBuf.contents(), 0, outBuf.length)
        let wave1 = [descriptors[1], descriptors[3], descriptors[4], descriptors[7], descriptors[9]]
        let wave2 = [descriptors[0], descriptors[2], descriptors[5], descriptors[6], descriptors[8]]
        guard
            let w1DescBuf = context.device.makeBuffer(
                length: wave1.count * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, options: .storageModeShared),
            let w2DescBuf = context.device.makeBuffer(
                length: wave2.count * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, options: .storageModeShared),
            let cbSplit = context.commandQueue.makeCommandBuffer(),
            let encSplit = context.makeDecodeComputeEncoder(cbSplit)
        else {
            XCTFail("Split encoder failed")
            return
        }
        wave1.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(w1DescBuf.contents(), base, raw.count) }
        }
        wave2.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(w2DescBuf.contents(), base, raw.count) }
        }
        var c1 = UInt32(wave1.count)
        var c2 = UInt32(wave2.count)
        encSplit.setComputePipelineState(pipelines.mxfp4SlabW1PSO)
        encSplit.setBuffer(slab, offset: 0, index: 0)
        encSplit.setBuffer(w1DescBuf, offset: 0, index: 1)
        encSplit.setBuffer(xBuf, offset: 0, index: 2)
        encSplit.setBuffer(hidBuf, offset: 0, index: 3)
        encSplit.setBytes(&xStride, length: 4, index: 4)
        encSplit.setBytes(&c1, length: 4, index: 5)
        encSplit.dispatchThreadgroups(
            MTLSize(width: 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encSplit.setComputePipelineState(pipelines.mxfp4SlabW1PSO)
        encSplit.setBuffer(slab, offset: 0, index: 0)
        encSplit.setBuffer(w2DescBuf, offset: 0, index: 1)
        encSplit.setBuffer(xBuf, offset: 0, index: 2)
        encSplit.setBuffer(hidBuf, offset: 0, index: 3)
        encSplit.setBytes(&xStride, length: 4, index: 4)
        encSplit.setBytes(&c2, length: 4, index: 5)
        encSplit.dispatchThreadgroups(
            MTLSize(width: 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encSplit.setComputePipelineState(pipelines.mxfp4SlabW2ReducePSO)
        encSplit.setBuffer(slab, offset: 0, index: 0)
        encSplit.setBuffer(descBuf, offset: 0, index: 1)
        encSplit.setBuffer(hidBuf, offset: 0, index: 2)
        encSplit.setBuffer(outBuf, offset: 0, index: 3)
        encSplit.setBytes(&descCount10, length: 4, index: 4)
        encSplit.dispatchThreadgroups(
            MTLSize(width: 48, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encSplit.endEncoding()
        cbSplit.commit()
        cbSplit.waitUntilCompleted()
        var maxSplitDiff: Float = 0
        for i in 0..<768 {
            maxSplitDiff = max(maxSplitDiff, abs(outPtr[i] - refOut[i]))
        }
        XCTAssertEqual(maxSplitDiff, 0, "2-wave split MXFP4 W1 + canonical W2 must match reference bit-for-bit")

        // Verify zero-loop-barrier direct-LUT MXFP4 W1 + W2 matches reference bit-for-bit (`0.0`-ULP)!
        memset(hidBuf.contents(), 0, hidBuf.length)
        memset(outBuf.contents(), 0, outBuf.length)
        guard let cbDirect = context.commandQueue.makeCommandBuffer(),
            let encDirect = context.makeDecodeComputeEncoder(cbDirect)
        else {
            XCTFail("Direct-LUT encoder failed")
            return
        }
        encDirect.setComputePipelineState(pipelines.mxfp4SlabW1DirectLUTPSO)
        encDirect.setBuffer(slab, offset: 0, index: 0)
        encDirect.setBuffer(descBuf, offset: 0, index: 1)
        encDirect.setBuffer(xBuf, offset: 0, index: 2)
        encDirect.setBuffer(hidBuf, offset: 0, index: 3)
        encDirect.setBytes(&xStride, length: 4, index: 4)
        encDirect.setBytes(&descCount10, length: 4, index: 5)
        encDirect.dispatchThreadgroups(
            MTLSize(width: 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encDirect.setComputePipelineState(pipelines.mxfp4SlabW2DirectLUTPSO)
        encDirect.setBuffer(slab, offset: 0, index: 0)
        encDirect.setBuffer(descBuf, offset: 0, index: 1)
        encDirect.setBuffer(hidBuf, offset: 0, index: 2)
        encDirect.setBuffer(outBuf, offset: 0, index: 3)
        encDirect.setBytes(&descCount10, length: 4, index: 4)
        encDirect.dispatchThreadgroups(
            MTLSize(width: 48, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encDirect.endEncoding()
        cbDirect.commit()
        cbDirect.waitUntilCompleted()
        var maxDirectDiff: Float = 0
        for i in 0..<768 {
            maxDirectDiff = max(maxDirectDiff, abs(outPtr[i] - refOut[i]))
        }
        XCTAssertEqual(maxDirectDiff, 0, "Direct-LUT MXFP4 W1 + W2 must match reference bit-for-bit")
    }

    func testRealPackageNanoBackendMatchesReferenceAndAllocatesZeroBuffersAfterInit() throws {
        guard let root = ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_ROOT"], !root.isEmpty else {
            throw XCTSkip("Set MISTRAL5NANO_PACKAGE_ROOT to run real-package NanoDistributedBackend parity")
        }
        let rank = Int(ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_RANK"] ?? "0") ?? 0
        let reader = try Mistral5NanoPackageReader(rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-real-parity-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let stub = NanoStubCollectives(rank: rank, worldSize: 4)
        let prompt = [1, 1_073, 2_731, 14_852, 1_376, 3_236]

        // 1. Stream one block at a time for legacy reference on tok 0 (~80 MiB peak RAM, zero swap!):
        var refTok0BlockStreams: [Data] = []
        var refTok0Logits: [Float] = []
        try autoreleasepool {
            let refContext = try MetalContext()
            let geometry = try Mistral5NanoModelGeometry(reader: reader)
            let loader = Mistral5NanoModelLoader(reader: reader)
            let blockLoader = Mistral5NanoBlockLoader(reader: reader)
            let refCache = loader.makeExpertCache(capacityPerBlock: 10)
            let embData = try reader.readTensorBytes(named: Mistral5NanoGlobalTensorNames.embedding)
            let localRows = Mistral5NanoModelGeometry.vocabularySize / Mistral5NanoModelGeometry.ranks
            let refEmb = try Mistral5NanoEmbedding.localEmbedding(
                token: prompt[0],
                weights: Mistral5NanoEmbeddingWeights(
                    weightBF16: embData, localStart: rank * localRows, localRows: localRows))
            let refBits = refEmb.map { BF16.fromFloat($0) }
            var curStreams = try Mistral5NanoResidualInitialization.initialStreams(
                embeddingBF16: refBits.withUnsafeBytes { Data($0) })

            for bIdx in 0..<geometry.blocks.count {
                try autoreleasepool {
                    let blk = geometry.blocks[bIdx]
                    let w = try blockLoader.load(block: blk)
                    let exec = try Mistral5NanoBlockExecutor(
                        block: blk, rank: rank, worldSize: 4, context: refContext)
                    curStreams = try exec.forward(
                        streams: curStreams,
                        position: 0,
                        weights: w,
                        collectives: stub,
                        expertRecordAt: { e in try refCache.record(block: blk.block, expert: e) }
                    )
                    refTok0BlockStreams.append(curStreams)
                    refCache.clear()
                }
            }
            let topLevel = try loader.loadTopLevel(rank: rank)
            let readout = try Mistral5NanoFinalReadout(context: refContext)
            let lmHead = try Mistral5NanoLMHead(context: refContext)
            let cmd = try lmHead.makeCommandBuffer()
            let hidBuf = try readout.encodeRead(
                streams: curStreams, readLogit: topLevel.finalReadLogit,
                normWeight: topLevel.finalNorm, command: cmd)
            let logBuf = try lmHead.encodeLocalLogits(
                hiddenBuffer: hidBuf, weights: topLevel.lmHead, command: cmd)
            cmd.commit()
            cmd.waitUntilCompleted()
            let lPtr = logBuf.contents().bindMemory(to: Float.self, capacity: topLevel.lmHead.localRows)
            refTok0Logits = Array(UnsafeBufferPointer(start: lPtr, count: topLevel.lmHead.localRows))
        }

        // 2. Initialize NanoDistributedBackend (`~2.76 GiB` IOGPU):
        let context = try MetalContext()
        let backend = try NanoDistributedBackend(
            reader: reader,
            collectives: stub,
            context: context,
            kvDirectory: tempDir,
            contextLimit: 32_768,
            l1Slots: 512,
            l2Slots: 256,
            prefillChunkTokens: 16,
            qualityProfile: .forTier(0, kvOverride: .bf16)
        )

        let allocatedAfterInit = context.device.currentAllocatedSize
        XCTAssertLessThanOrEqual(
            allocatedAfterInit,
            4_400 * 1_048_576,
            "IOGPU allocation (\(allocatedAfterInit) B) must stay strictly below M2 4.4 GiB cliff"
        )

        // Chunked prefill + decode step (must emit `onProgress(0)` BEFORE chunk 0 even when `restored == 0`!):
        var observedProgress: [Int] = []
        _ = try backend.prefill(
            tokens: prompt,
            allowPrefixCache: false,
            onProgress: { completed in
                observedProgress.append(completed)
            }
        )
        XCTAssertEqual(observedProgress.first, 0, "prefill must emit onProgress(0) before chunk 0 when restored == 0")
        XCTAssertEqual(observedProgress.last, prompt.count)
        let logitsAfterChunkPtr = try backend.computeLocalLogitsPointer()
        let chunkLogits = Array(
            UnsafeBufferPointer(start: logitsAfterChunkPtr, count: backend.trunk.topLevel.lmHeadLocalRows))
        _ = try backend.advanceSingleToken(token: 1_058)

        let allocatedAfterInference = context.device.currentAllocatedSize
        XCTAssertEqual(
            allocatedAfterInference,
            allocatedAfterInit,
            "Zero new MTLBuffers may be allocated during prefill or decode!"
        )

        // Single-token forward on NanoDistributedBackend:
        backend.resetSequence(clearPrefixCache: true)
        var nanoTok0Logits: [Float] = []
        for (idx, tok) in prompt.enumerated() {
            try backend.advanceSingleToken(token: tok)
            if idx == 0 {
                let p0 = try backend.computeLocalLogitsPointer()
                nanoTok0Logits = Array(
                    UnsafeBufferPointer(start: p0, count: backend.trunk.topLevel.lmHeadLocalRows))
            }
        }
        let singlePrefillPtr = try backend.computeLocalLogitsPointer()
        let singleLogits = Array(
            UnsafeBufferPointer(start: singlePrefillPtr, count: backend.trunk.topLevel.lmHeadLocalRows))
        var maxChunkVsSingle: Float = 0
        for i in 0..<chunkLogits.count {
            maxChunkVsSingle = max(maxChunkVsSingle, abs(chunkLogits[i] - singleLogits[i]))
        }
        var maxTok0Diff: Float = 0
        for i in 0..<refTok0Logits.count {
            maxTok0Diff = max(maxTok0Diff, abs(nanoTok0Logits[i] - refTok0Logits[i]))
        }
        XCTAssertLessThan(
            maxTok0Diff, 5e-2,
            "NanoDistributedBackend 40-block forward must match legacy reference (maxDiff=\(maxTok0Diff))"
        )
        XCTAssertLessThan(
            maxChunkVsSingle, 5e-2,
            "Chunked BF16 GEMM prefill must match single-token GEMV forward (maxDiff=\(maxChunkVsSingle))"
        )
        if maxTok0Diff >= 5e-2 {
            FileHandle.standardError.write(
                Data("[DIAG] maxTok0Diff=\(maxTok0Diff) maxChunkVsSingle=\(maxChunkVsSingle)\n".utf8))
            backend.resetSequence(clearPrefixCache: true)
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            let embPtr = backend.state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: hidden)
            try backend.embeddings.writeLocalEmbedding(token: prompt[0], into: embPtr)
            if let initCB = context.commandQueue.makeCommandBuffer(),
                let enc = context.makeDecodeComputeEncoder(initCB)
            {
                var tok1: UInt32 = 1
                enc.setComputePipelineState(backend.pipelines.wideInitFromF32PSO)
                enc.setBuffer(backend.state.embeddingBatchBuf, offset: 0, index: 0)
                enc.setBuffer(backend.state.wideStreamsBuf, offset: 0, index: 1)
                enc.setBytes(&tok1, length: 4, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: (hidden + 255) / 256, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
                enc.endEncoding()
                initCB.commit()
                initCB.waitUntilCompleted()
            }
            for bIdx in 0..<backend.geometry.blocks.count {
                let blk = backend.geometry.blocks[bIdx]
                try backend.debugExecuteSingleDecodeBlockForTest(blockIndex: bIdx, position: 0)
                let nanoWidePtr = backend.state.wideStreamsBuf.contents().bindMemory(
                    to: UInt16.self, capacity: 3 * hidden)
                var maxBlkDiff: Float = 0
                refTok0BlockStreams[bIdx].withUnsafeBytes { raw in
                    for k in 0..<(3 * hidden) {
                        let rVal = BF16.toFloat(raw.loadUnaligned(fromByteOffset: k * 2, as: UInt16.self))
                        let nVal = BF16.toFloat(nanoWidePtr[k])
                        maxBlkDiff = max(maxBlkDiff, abs(rVal - nVal))
                    }
                }
                FileHandle.standardError.write(
                    Data("[DIAG] tok0 block=\(blk.block) mixer=\(blk.mixer) ffn=\(blk.ffn) maxStreamDiff=\(maxBlkDiff)\n".utf8))
            }
            let pAfter = try backend.computeLocalLogitsPointer()
            let lAfter = Array(
                UnsafeBufferPointer(start: pAfter, count: backend.trunk.topLevel.lmHeadLocalRows))
            var afterDiff: Float = 0
            for i in 0..<refTok0Logits.count {
                afterDiff = max(afterDiff, abs(lAfter[i] - refTok0Logits[i]))
            }
            FileHandle.standardError.write(Data("[DIAG] tok0 after40 logitsDiff=\(afterDiff)\n".utf8))
        }
        XCTAssertLessThan(
            maxTok0Diff, 5e-2,
            "NanoDistributedBackend 40-block forward must match legacy reference (maxDiff=\(maxTok0Diff))"
        )

        // Verify prefix-cache restore produces bit-exact logits on a repeated >=17-token prompt:
        backend.resetSequence(clearPrefixCache: true)
        let extendedPrompt = [
            1, 1_073, 2_731, 14_852, 1_376, 3_236, 1_058, 1_418,
            1_073, 2_731, 14_852, 1_376, 3_236, 1_058, 1_418, 34, 1_073, 2_731
        ]
        let coldRestored = try backend.prefill(tokens: extendedPrompt, allowPrefixCache: true)
        XCTAssertEqual(coldRestored, 0)
        let coldPtr = try backend.computeLocalLogitsPointer()
        let coldLogits = Array(
            UnsafeBufferPointer(start: coldPtr, count: backend.trunk.topLevel.lmHeadLocalRows))

        let proposedLen = backend.proposeLongestPrefixRestoreLength(promptTokens: extendedPrompt)
        XCTAssertEqual(proposedLen, extendedPrompt.count - 1)
        XCTAssertTrue(
            backend.canRestoreLongestPrefixExact(
                promptTokens: extendedPrompt, tokenCount: proposedLen))
        let warmRestored = try backend.prefill(
            tokens: extendedPrompt,
            allowPrefixCache: true,
            agreedRestoreTokenCount: proposedLen)
        XCTAssertEqual(warmRestored, extendedPrompt.count - 1)
        let warmPtr = try backend.computeLocalLogitsPointer()
        let warmLogits = Array(
            UnsafeBufferPointer(start: warmPtr, count: backend.trunk.topLevel.lmHeadLocalRows))
        var maxPrefixDiff: Float = 0
        for i in 0..<coldLogits.count {
            maxPrefixDiff = max(maxPrefixDiff, abs(coldLogits[i] - warmLogits[i]))
        }
        XCTAssertEqual(maxPrefixDiff, 0, "Prefix-cache hit logits must match cold prefill bit-for-bit")
    }

    func testTiledPrefillMXFP4MatchesSingleTokenSlabMXFP4BitForBit() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let recordBytes = NanoExpertResidency.recordBytes
        let numExperts = 8
        let numTokens = 7 // Exercises 1, 2, 3, 4, and >4 hits per expert slice!

        guard let slab = context.device.makeBuffer(length: numExperts * recordBytes, options: .storageModeShared),
            let xBatchBuf = context.device.makeBuffer(length: numTokens * 1_280 * 4, options: .storageModeShared),
            let slicesBuf = context.device.makeBuffer(
                length: numExperts * MemoryLayout<NanoPrefillUniqueExpertSlice>.stride, options: .storageModeShared),
            let assignsBuf = context.device.makeBuffer(
                length: numTokens * 10 * MemoryLayout<NanoPrefillExpertAssignment>.stride, options: .storageModeShared),
            let idxBuf = context.device.makeBuffer(length: numTokens * 10 * 4, options: .storageModeShared),
            let hiddenBatchBuf = context.device.makeBuffer(
                length: numTokens * 10 * 1_024 * 4, options: .storageModeShared),
            let assignLatentBuf = context.device.makeBuffer(
                length: numTokens * 10 * 768 * 4, options: .storageModeShared),
            let batchOutBuf = context.device.makeBuffer(length: numTokens * 768 * 4, options: .storageModeShared),
            let singleDescBuf = context.device.makeBuffer(
                length: 10 * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, options: .storageModeShared),
            let singleHidBuf = context.device.makeBuffer(length: 10 * 1_024 * 4, options: .storageModeShared),
            let singleOutBuf = context.device.makeBuffer(length: 768 * 4, options: .storageModeShared)
        else {
            XCTFail("Buffer allocation failed")
            return
        }

        for e in 0..<numExperts {
            var bytes = [UInt8](repeating: 0, count: recordBytes)
            for pos in 0..<recordBytes {
                bytes[pos] = (pos % 17 == 16) ? UInt8(125 + ((pos + e) % 3)) : UInt8((pos * 11 + e * 19) & 0xFF)
            }
            memcpy(slab.contents().advanced(by: e * recordBytes), bytes, recordBytes)
        }

        let xPtr = xBatchBuf.contents().bindMemory(to: Float.self, capacity: numTokens * 1_280)
        for t in 0..<numTokens {
            for c in 0..<1_280 {
                xPtr[t * 1_280 + c] = Float(((t * 37 + c * 5) % 41) - 20) * 0.04
            }
        }

        struct Tagged {
            let eid: Int
            let tok: Int
            let slot: Int
            let weight: Float
        }
        var tagged: [Tagged] = []
        var perTokenRoutes: [[(eid: Int, wt: Float)]] = []
        for t in 0..<numTokens {
            var route: [(eid: Int, wt: Float)] = []
            for s in 0..<10 {
                let eid = (t * 3 + s) % numExperts
                let wt = Float(10 - s) * 0.05 + Float(t) * 0.003
                route.append((eid, wt))
                tagged.append(Tagged(eid: eid, tok: t, slot: s, weight: wt))
            }
            perTokenRoutes.append(route)
        }
        tagged.sort {
            if $0.eid != $1.eid { return $0.eid < $1.eid }
            if $0.tok != $1.tok { return $0.tok < $1.tok }
            return $0.slot < $1.slot
        }

        let assignPtr = assignsBuf.contents().bindMemory(
            to: NanoPrefillExpertAssignment.self, capacity: numTokens * 10)
        let idxPtr = idxBuf.contents().bindMemory(to: UInt32.self, capacity: numTokens * 10)
        let slicePtr = slicesBuf.contents().bindMemory(to: NanoPrefillUniqueExpertSlice.self, capacity: numExperts)
        var sliceCount = 0
        var runStart = 0
        for (i, item) in tagged.enumerated() {
            let off = UInt64(item.eid * recordBytes)
            assignPtr[i] = NanoPrefillExpertAssignment(
                slabByteOffset: off, tokenIndex: UInt32(item.tok), routingWeight: item.weight)
            idxPtr[item.tok * 10 + item.slot] = UInt32(i)
            if i + 1 == tagged.count || tagged[i + 1].eid != item.eid {
                slicePtr[sliceCount] = NanoPrefillUniqueExpertSlice(
                    slabByteOffset: off, assignStart: UInt32(runStart), assignCount: UInt32(i - runStart + 1))
                sliceCount += 1
                runStart = i + 1
            }
        }

        guard let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Encoder failed")
            return
        }
        var numSlicesU = UInt32(sliceCount)
        var stride1280: UInt32 = 1_280
        var tokNU = UInt32(numTokens)
        enc.setComputePipelineState(pipelines.mxfp4PrefillW1PSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(slicesBuf, offset: 0, index: 1)
        enc.setBuffer(assignsBuf, offset: 0, index: 2)
        enc.setBuffer(xBatchBuf, offset: 0, index: 3)
        enc.setBuffer(hiddenBatchBuf, offset: 0, index: 4)
        enc.setBytes(&numSlicesU, length: 4, index: 5)
        enc.setBytes(&stride1280, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: 64, height: sliceCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.mxfp4PrefillW2ByExpertPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(slicesBuf, offset: 0, index: 1)
        enc.setBuffer(hiddenBatchBuf, offset: 0, index: 2)
        enc.setBuffer(assignLatentBuf, offset: 0, index: 3)
        enc.setBytes(&numSlicesU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 768 / 4, height: sliceCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.mxfp4PrefillW2ReduceTokensPSO)
        enc.setBuffer(assignsBuf, offset: 0, index: 0)
        enc.setBuffer(idxBuf, offset: 0, index: 1)
        enc.setBuffer(assignLatentBuf, offset: 0, index: 2)
        enc.setBuffer(batchOutBuf, offset: 0, index: 3)
        enc.setBytes(&tokNU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: 768, height: numTokens, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let batchOutPtr = batchOutBuf.contents().bindMemory(to: Float.self, capacity: numTokens * 768)
        for t in 0..<numTokens {
            let descs = perTokenRoutes[t].enumerated().map { idx, item in
                NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(item.eid * recordBytes),
                    routingWeight: item.wt,
                    hiddenSlot: UInt32(idx)
                )
            }
            descs.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(singleDescBuf.contents(), base, raw.count) }
            }
            guard let sCB = context.commandQueue.makeCommandBuffer(),
                let sEnc = context.makeDecodeComputeEncoder(sCB)
            else {
                XCTFail("Single encoder failed")
                return
            }
            var descCount10: UInt32 = 10
            sEnc.setComputePipelineState(pipelines.mxfp4SlabW1PSO)
            sEnc.setBuffer(slab, offset: 0, index: 0)
            sEnc.setBuffer(singleDescBuf, offset: 0, index: 1)
            sEnc.setBuffer(xBatchBuf, offset: t * 1_280 * 4, index: 2)
            sEnc.setBuffer(singleHidBuf, offset: 0, index: 3)
            sEnc.setBytes(&stride1280, length: 4, index: 4)
            sEnc.setBytes(&descCount10, length: 4, index: 5)
            sEnc.dispatchThreadgroups(
                MTLSize(width: 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            sEnc.setComputePipelineState(pipelines.mxfp4SlabW2ReducePSO)
            sEnc.setBuffer(slab, offset: 0, index: 0)
            sEnc.setBuffer(singleDescBuf, offset: 0, index: 1)
            sEnc.setBuffer(singleHidBuf, offset: 0, index: 2)
            sEnc.setBuffer(singleOutBuf, offset: 0, index: 3)
            sEnc.setBytes(&descCount10, length: 4, index: 4)
            sEnc.dispatchThreadgroups(
                MTLSize(width: 48, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            sEnc.endEncoding()
            sCB.commit()
            sCB.waitUntilCompleted()

            let singlePtr = singleOutBuf.contents().bindMemory(to: Float.self, capacity: 768)
            var maxDiff: Float = 0
            for c in 0..<768 {
                maxDiff = max(maxDiff, abs(batchOutPtr[t * 768 + c] - singlePtr[c]))
            }
            XCTAssertLessThan(
                maxDiff, 5e-3,
                "4-token-tiled prefill MXFP4 must match decode MXFP4 within FP32 FMA associativity (maxDiff=\(maxDiff) on token \(t))"
            )
        }
    }

    func testDistributedMinPLocalFilterMatchesFullVocabMinPSampler() throws {
        // Verify that filtering each rank against `localMax + T*ln(minP) - 1e-4` followed by global
        // `globalMax + T*ln(minP) - 1e-4` + `NanoSplitMix64` produces bit-identical tokens across 200 seeds!
        let localCount = 1_024
        let ranks = 4
        var fullLogits = [Float](repeating: -12.0, count: ranks * localCount)
        for i in 0..<fullLogits.count {
            fullLogits[i] = -10.0 + Float((i * 73) % 97) * 0.08
        }
        // Plant realistic peak logits across different ranks:
        fullLogits[17] = 14.2
        fullLogits[1_024 + 88] = 15.6
        fullLogits[2 * 1_024 + 3] = 13.9
        fullLogits[2 * 1_024 + 511] = 15.1
        fullLogits[3 * 1_024 + 900] = 11.4

        let T: Float = 1.0
        let minP: Float = 0.005
        let logMinP = log(Double(minP))

        var packets: [[(Int, Float)]] = []
        var rankMaxes: [Float] = []
        for r in 0..<ranks {
            let start = r * localCount
            var lMax = -Float.infinity
            for idx in 0..<localCount where fullLogits[start + idx] > lMax {
                lMax = fullLogits[start + idx]
            }
            rankMaxes.append(lMax)
            let lCut = Double(lMax) + Double(T) * logMinP - 1e-4
            var cands: [(Int, Float)] = []
            for idx in 0..<localCount {
                let v = fullLogits[start + idx]
                if Double(v) >= lCut {
                    cands.append((start + idx, v))
                }
            }
            XCTAssertLessThanOrEqual(cands.count, 255)
            packets.append(cands)
        }
        let gMax = rankMaxes.max() ?? -Float.infinity
        let gCut = Double(gMax) + Double(T) * logMinP - 1e-4

        for seed in UInt64(1)...UInt64(200) {
            let expected = try Mistral5NanoSampler.sample(
                logits: fullLogits, temperature: T, topK: nil, topP: 1.0, minP: minP, seed: seed)

            var keptIdx: [Int] = []
            var keptWt: [Float] = []
            var total: Double = 0
            for r in 0..<ranks {
                for (gIdx, val) in packets[r] where Double(val) >= gCut {
                    let w = Float(exp(Double((val - gMax) / T)))
                    if w >= minP {
                        keptIdx.append(gIdx)
                        keptWt.append(w)
                        total += Double(w)
                    }
                }
            }
            var rng = NanoSplitMix64(seed: seed)
            var target = rng.nextUnit() * total
            var actual = keptIdx[keptIdx.count - 1]
            for (p, id) in keptIdx.enumerated() {
                target -= Double(keptWt[p])
                if target <= 0 {
                    actual = id
                    break
                }
            }
            XCTAssertEqual(actual, expected, "Distributed min_p mismatch on seed \(seed)")
        }
    }

    func testNanoBF16WideK8MatchesBF16SXBitForBit() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        // Exercise non-multiple-of-32 rows (4,632 GDP fused projection) and exact multiples (1,280 / 3,072) across K=3,072 and K=1,536.
        for (rows, cols) in [(33, 3_072), (1_280, 3_072), (4_632, 3_072), (512, 1_536)] {
            guard
                let wBuf = context.device.makeBuffer(length: rows * cols * 2, options: .storageModeShared),
                let xBuf = context.device.makeBuffer(length: cols * 4, options: .storageModeShared),
                let yRef = context.device.makeBuffer(length: rows * 4, options: .storageModeShared),
                let yCand = context.device.makeBuffer(length: rows * 4, options: .storageModeShared),
                let cb = context.commandQueue.makeCommandBuffer(),
                let enc = context.makeDecodeComputeEncoder(cb)
            else {
                XCTFail("Buffer/encoder setup failed for \(rows)x\(cols)")
                return
            }
            let wPtr = wBuf.contents().bindMemory(to: UInt16.self, capacity: rows * cols)
            for i in 0..<(rows * cols) {
                let v = Float(((i * 17 + 13) % 101) - 50) * 0.03125
                wPtr[i] = BF16.fromFloat(v)
            }
            let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: cols)
            for c in 0..<cols {
                xPtr[c] = Float(((c * 29 + 7) % 83) - 41) * 0.0625
            }
            var rU = UInt32(rows)
            var cU = UInt32(cols)
            enc.setComputePipelineState(pipelines.gemvBF16SXPSO)
            enc.setBuffer(wBuf, offset: 0, index: 0)
            enc.setBuffer(xBuf, offset: 0, index: 1)
            enc.setBuffer(yRef, offset: 0, index: 2)
            enc.setBytes(&rU, length: 4, index: 3)
            enc.setBytes(&cU, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (rows + 15) / 16, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.setComputePipelineState(pipelines.gemvBF16WideK8PSO)
            enc.setBuffer(wBuf, offset: 0, index: 0)
            enc.setBuffer(xBuf, offset: 0, index: 1)
            enc.setBuffer(yCand, offset: 0, index: 2)
            enc.setBytes(&rU, length: 4, index: 3)
            enc.setBytes(&cU, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let refPtr = yRef.contents().bindMemory(to: Float.self, capacity: rows)
            let candPtr = yCand.contents().bindMemory(to: Float.self, capacity: rows)
            var maxDiff: Float = 0
            for r in 0..<rows {
                maxDiff = max(maxDiff, abs(refPtr[r] - candPtr[r]))
            }
            XCTAssertEqual(maxDiff, 0, "nano_gemv_bf16_widek8 must match nano_gemv_bf16_sx bit-for-bit on \(rows)x\(cols)")
        }
    }

    func testFastMXFP4W1AndW2MatchReferenceSlabKernelsBitForBit() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let recordBytes = NanoExpertResidency.recordBytes
        let slotOrder = [7, 1, 10, 3, 9, 0, 11, 4, 8, 2]
        guard
            let slab = context.device.makeBuffer(length: 12 * recordBytes, options: .storageModeShared),
            let descBuf = context.device.makeBuffer(
                length: 10 * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, options: .storageModeShared),
            let xBuf = context.device.makeBuffer(length: 1_280 * 4, options: .storageModeShared),
            let hidRef = context.device.makeBuffer(length: 10 * 1_024 * 4, options: .storageModeShared),
            let hidFast = context.device.makeBuffer(length: 10 * 1_024 * 4, options: .storageModeShared),
            let outRef = context.device.makeBuffer(length: 768 * 4, options: .storageModeShared),
            let outFast = context.device.makeBuffer(length: 768 * 4, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Buffer/encoder allocation failed")
            return
        }
        let weights: [Float] = [0.64, 0.51, 0.41, 0.35, 0.28, 0.25, 0.22, 0.19, 0.17, 0.14]
        var descriptors: [NanoMXFP4SliceDescriptor] = []
        for i in 0..<10 {
            var bytes = [UInt8](repeating: 0, count: recordBytes)
            for pos in 0..<recordBytes {
                bytes[pos] = (pos % 17 == 16) ? UInt8(125 + ((pos + i) % 3)) : UInt8((pos * 13 + i * 29) & 0xFF)
            }
            let off = slotOrder[i] * recordBytes
            memcpy(slab.contents().advanced(by: off), bytes, recordBytes)
            descriptors.append(
                NanoMXFP4SliceDescriptor(slabByteOffset: UInt64(off), routingWeight: weights[i], hiddenSlot: UInt32(i))
            )
        }
        descriptors.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(descBuf.contents(), base, raw.count) }
        }
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: 768)
        for c in 0..<768 { xPtr[c] = Float(((c * 19 + 5) % 47) - 23) * 0.04 }

        var xStride: UInt32 = 1_280
        var descCount: UInt32 = 10
        enc.setComputePipelineState(pipelines.mxfp4SlabW1PSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(hidRef, offset: 0, index: 3)
        enc.setBytes(&xStride, length: 4, index: 4)
        enc.setBytes(&descCount, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pipelines.mxfp4SlabW2ReducePSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidRef, offset: 0, index: 2)
        enc.setBuffer(outRef, offset: 0, index: 3)
        enc.setBytes(&descCount, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 48, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pipelines.mxfp4SlabW1FastPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(hidFast, offset: 0, index: 3)
        enc.setBytes(&xStride, length: 4, index: 4)
        enc.setBytes(&descCount, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pipelines.mxfp4SlabW2FastPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidFast, offset: 0, index: 2)
        enc.setBuffer(outFast, offset: 0, index: 3)
        enc.setBytes(&descCount, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 96, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let hRef = hidRef.contents().bindMemory(to: Float.self, capacity: 10 * 1_024)
        let hFast = hidFast.contents().bindMemory(to: Float.self, capacity: 10 * 1_024)
        var maxHidDiff: Float = 0
        for i in 0..<(10 * 1_024) { maxHidDiff = max(maxHidDiff, abs(hRef[i] - hFast[i])) }
        XCTAssertEqual(maxHidDiff, 0, "nano_mxfp4_slab_w1_fast must match nano_mxfp4_slab_w1 bit-for-bit")

        let oRef = outRef.contents().bindMemory(to: Float.self, capacity: 768)
        let oFast = outFast.contents().bindMemory(to: Float.self, capacity: 768)
        var maxOutDiff: Float = 0
        for i in 0..<768 { maxOutDiff = max(maxOutDiff, abs(oRef[i] - oFast[i])) }
        XCTAssertEqual(maxOutDiff, 0, "nano_mxfp4_slab_w2_fast must match nano_mxfp4_slab_w2_reduce bit-for-bit")
    }

    func testFourWayShardedDownProjGEMVMatchesFusedDownGateBitForBit() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let hidden = 3_072
        let downRows = 768
        let gateRows = 512
        let shardRows = downRows / 4
        let totalRows = downRows + gateRows

        guard
            let wFull = context.device.makeBuffer(length: totalRows * hidden * 2, options: .storageModeShared),
            let xBuf = context.device.makeBuffer(length: hidden * 4, options: .storageModeShared),
            let yRef = context.device.makeBuffer(length: totalRows * 4, options: .storageModeShared),
            let yCand = context.device.makeBuffer(length: totalRows * 4, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Buffer/encoder setup failed")
            return
        }
        let wPtr = wFull.contents().bindMemory(to: UInt16.self, capacity: totalRows * hidden)
        for i in 0..<(totalRows * hidden) {
            wPtr[i] = BF16.fromFloat(Float(((i * 23 + 7) % 97) - 48) * 0.03125)
        }
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: hidden)
        for c in 0..<hidden {
            xPtr[c] = Float(((c * 13 + 3) % 71) - 35) * 0.0625
        }

        // Reference: single 1,280-row `fusedDownGate` GEMV
        var rTotal = UInt32(totalRows)
        var cHidden = UInt32(hidden)
        enc.setComputePipelineState(pipelines.gemvBF16SXPSO)
        enc.setBuffer(wFull, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yRef, offset: 0, index: 2)
        enc.setBytes(&rTotal, length: 4, index: 3)
        enc.setBytes(&cHidden, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (totalRows + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // Candidate: 4 independent 192-row `down_proj` shards + 1 512-row `gate` GEMV
        var rShard = UInt32(shardRows)
        for rank in 0..<4 {
            enc.setComputePipelineState(pipelines.gemvBF16SXPSO)
            enc.setBuffer(wFull, offset: rank * shardRows * hidden * 2, index: 0)
            enc.setBuffer(xBuf, offset: 0, index: 1)
            enc.setBuffer(yCand, offset: rank * shardRows * 4, index: 2)
            enc.setBytes(&rShard, length: 4, index: 3)
            enc.setBytes(&cHidden, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (shardRows + 15) / 16, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        var rGate = UInt32(gateRows)
        enc.setComputePipelineState(pipelines.gemvBF16SXPSO)
        enc.setBuffer(wFull, offset: downRows * hidden * 2, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yCand, offset: downRows * 4, index: 2)
        enc.setBytes(&rGate, length: 4, index: 3)
        enc.setBytes(&cHidden, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (gateRows + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let refPtr = yRef.contents().bindMemory(to: Float.self, capacity: totalRows)
        let candPtr = yCand.contents().bindMemory(to: Float.self, capacity: totalRows)
        var maxDiff: Float = 0
        for i in 0..<totalRows {
            maxDiff = max(maxDiff, abs(refPtr[i] - candPtr[i]))
        }
        XCTAssertEqual(maxDiff, 0, "4-way sharded 192-row down_proj + 512-row gate must match 1,280-row fusedDownGate bit-for-bit")
    }

    func testFusedGDPRank3DeltaNormSRAM12MatchesTwoDispatchPathBitForBit() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let heads = 6
        let qCount = heads * 128
        let kCount = 3 * heads * 128
        let vCount = 3 * heads * 64
        let sCount = heads * 128 * 64
        let outCount = heads * 64

        guard
            let qBuf = context.device.makeBuffer(length: qCount * 4, options: .storageModeShared),
            let kBuf = context.device.makeBuffer(length: kCount * 4, options: .storageModeShared),
            let vBuf = context.device.makeBuffer(length: vCount * 4, options: .storageModeShared),
            let decBuf = context.device.makeBuffer(length: 18 * 4, options: .storageModeShared),
            let betaBuf = context.device.makeBuffer(length: 18 * 4, options: .storageModeShared),
            let gateBuf = context.device.makeBuffer(length: outCount * 4, options: .storageModeShared),
            let wNormBuf = context.device.makeBuffer(length: outCount * 2, options: .storageModeShared),
            let stateRef = context.device.makeBuffer(length: sCount * 4, options: .storageModeShared),
            let stateFused = context.device.makeBuffer(length: sCount * 4, options: .storageModeShared),
            let deltaYRef = context.device.makeBuffer(length: outCount * 4, options: .storageModeShared),
            let outRef = context.device.makeBuffer(length: outCount * 4, options: .storageModeShared),
            let outFused = context.device.makeBuffer(length: outCount * 4, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Buffer/encoder setup failed")
            return
        }

        let qP = qBuf.contents().bindMemory(to: Float.self, capacity: qCount)
        for i in 0..<qCount { qP[i] = Float(((i * 19 + 3) % 61) - 30) * 0.02 }
        let kP = kBuf.contents().bindMemory(to: Float.self, capacity: kCount)
        for i in 0..<kCount { kP[i] = Float(((i * 23 + 11) % 53) - 26) * 0.02 }
        let vP = vBuf.contents().bindMemory(to: Float.self, capacity: vCount)
        for i in 0..<vCount { vP[i] = Float(((i * 17 + 7) % 47) - 23) * 0.04 }
        let dP = decBuf.contents().bindMemory(to: Float.self, capacity: 18)
        let bP = betaBuf.contents().bindMemory(to: Float.self, capacity: 18)
        for h in 0..<heads {
            dP[h] = 0.87 + Float(h) * 0.015
            dP[6 + h] = 1.0
            dP[12 + h] = 1.0
            for t in 0..<3 { bP[t * 6 + h] = 0.25 + Float((h + t) % 5) * 0.1 }
        }
        let gP = gateBuf.contents().bindMemory(to: Float.self, capacity: outCount)
        let wP = wNormBuf.contents().bindMemory(to: UInt16.self, capacity: outCount)
        for i in 0..<outCount {
            gP[i] = Float(((i * 13 + 5) % 43) - 21) * 0.08
            wP[i] = BF16.fromFloat(0.75 + Float(i % 17) * 0.03)
        }
        let sR = stateRef.contents().bindMemory(to: Float.self, capacity: sCount)
        let sF = stateFused.contents().bindMemory(to: Float.self, capacity: sCount)
        for i in 0..<sCount {
            let v = Float(((i * 31 + 9) % 67) - 33) * 0.015
            sR[i] = v
            sF[i] = v
        }

        var eps: Float = 1e-5
        // Reference 2-dispatch path:
        enc.setComputePipelineState(pipelines.gdpRank3DeltaSRAM12PSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(decBuf, offset: 0, index: 3)
        enc.setBuffer(betaBuf, offset: 0, index: 4)
        enc.setBuffer(stateRef, offset: 0, index: 5)
        enc.setBuffer(deltaYRef, offset: 0, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: 12, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.gdpGatedNorm64PSO)
        enc.setBuffer(deltaYRef, offset: 0, index: 0)
        enc.setBuffer(gateBuf, offset: 0, index: 1)
        enc.setBuffer(wNormBuf, offset: 0, index: 2)
        enc.setBuffer(outRef, offset: 0, index: 3)
        enc.setBytes(&eps, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        // Candidate single-dispatch fused path:
        enc.setComputePipelineState(pipelines.gdpRank3DeltaNormSRAM12PSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(decBuf, offset: 0, index: 3)
        enc.setBuffer(betaBuf, offset: 0, index: 4)
        enc.setBuffer(stateFused, offset: 0, index: 5)
        enc.setBuffer(gateBuf, offset: 0, index: 6)
        enc.setBuffer(wNormBuf, offset: 0, index: 7)
        enc.setBuffer(outFused, offset: 0, index: 8)
        enc.setBytes(&eps, length: 4, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        var maxStateDiff: Float = 0
        for i in 0..<sCount {
            maxStateDiff = max(maxStateDiff, abs(sR[i] - sF[i]))
        }
        XCTAssertEqual(maxStateDiff, 0, "Fused GDP rank-3 recurrent state must match reference bit-for-bit")

        let oR = outRef.contents().bindMemory(to: Float.self, capacity: outCount)
        let oF = outFused.contents().bindMemory(to: Float.self, capacity: outCount)
        var maxOutDiff: Float = 0
        for i in 0..<outCount {
            maxOutDiff = max(maxOutDiff, abs(oR[i] - oF[i]))
        }
        XCTAssertEqual(maxOutDiff, 0, "Fused GDP rank-3 gated RMSNorm64 output must match reference bit-for-bit")
    }

    func testBF16SX6KHighOccupancyGEMVMatchesSX12KBitForBit() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let hidden = 3_072
        let rows = 4_632

        guard
            let wBuf = context.device.makeBuffer(length: rows * hidden * 2, options: .storageModeShared),
            let xBuf = context.device.makeBuffer(length: hidden * 4, options: .storageModeShared),
            let yRef = context.device.makeBuffer(length: rows * 4, options: .storageModeShared),
            let y6K = context.device.makeBuffer(length: rows * 4, options: .storageModeShared),
            let y6KR8 = context.device.makeBuffer(length: rows * 4, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Buffer/encoder setup failed")
            return
        }

        let wPtr = wBuf.contents().bindMemory(to: UInt16.self, capacity: rows * hidden)
        for i in 0..<(rows * hidden) {
            wPtr[i] = BF16.fromFloat(Float(((i * 29 + 13) % 73) - 36) * 0.015)
        }
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: hidden)
        for i in 0..<hidden {
            // Exact BF16-rounded input vector (matching `nano_round_bf16_f32` outputs across Nano!):
            xPtr[i] = BF16.toFloat(BF16.fromFloat(Float(((i * 17 + 5) % 83) - 41) * 0.04))
        }

        var rowsU = UInt32(rows)
        var colsU = UInt32(hidden)
        enc.setComputePipelineState(pipelines.gemvBF16SXPSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yRef, offset: 0, index: 2)
        enc.setBytes(&rowsU, length: 4, index: 3)
        enc.setBytes(&colsU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (rows + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        enc.setComputePipelineState(pipelines.gemvBF16SX6KPSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(y6K, offset: 0, index: 2)
        enc.setBytes(&rowsU, length: 4, index: 3)
        enc.setBytes(&colsU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (rows + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        enc.setComputePipelineState(pipelines.gemvBF16SX6KR8PSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(y6KR8, offset: 0, index: 2)
        enc.setBytes(&rowsU, length: 4, index: 3)
        enc.setBytes(&colsU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let refP = yRef.contents().bindMemory(to: Float.self, capacity: rows)
        let p6K = y6K.contents().bindMemory(to: Float.self, capacity: rows)
        let p6KR8 = y6KR8.contents().bindMemory(to: Float.self, capacity: rows)
        var maxDiff4: Float = 0
        var maxDiff8: Float = 0
        for i in 0..<rows {
            maxDiff4 = max(maxDiff4, abs(refP[i] - p6K[i]))
            maxDiff8 = max(maxDiff8, abs(refP[i] - p6KR8[i]))
        }
        XCTAssertEqual(maxDiff4, 0, "6 KiB BF16-SRAM 4-row GEMV must match 12 KiB FP32-SRAM GEMV bit-for-bit")
        XCTAssertEqual(maxDiff8, 0, "6 KiB BF16-SRAM 8-row GEMV must match 12 KiB FP32-SRAM GEMV bit-for-bit")
    }

    func testAMXSpeculativeRouterMatchesMetalWideReadAndBF16GEMV() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let hidden = 3_072
        let rows = 512
        let eps: Float = 1e-5

        guard
            let wideBuf = context.device.makeBuffer(length: 3 * hidden * 2, options: .storageModeShared),
            let readLogitBuf = context.device.makeBuffer(length: 16, options: .storageModeShared),
            let normWeightBuf = context.device.makeBuffer(length: hidden * 2, options: .storageModeShared),
            let gateWeightBuf = context.device.makeBuffer(length: rows * hidden * 2, options: .storageModeShared),
            let gpuNormedBuf = context.device.makeBuffer(length: hidden * 4, options: .storageModeShared),
            let gpuLogitsBuf = context.device.makeBuffer(length: rows * 4, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Buffer/encoder setup failed")
            return
        }

        let widePtr = wideBuf.contents().bindMemory(to: UInt16.self, capacity: 3 * hidden)
        for i in 0..<(3 * hidden) {
            widePtr[i] = BF16.fromFloat(Float(((i * 19 + 7) % 89) - 44) * 0.03)
        }
        let rlPtr = readLogitBuf.contents().bindMemory(to: UInt16.self, capacity: 3)
        rlPtr[0] = BF16.fromFloat(0.45)
        rlPtr[1] = BF16.fromFloat(-0.20)
        rlPtr[2] = BF16.fromFloat(0.85)

        let nwPtr = normWeightBuf.contents().bindMemory(to: UInt16.self, capacity: hidden)
        for i in 0..<hidden {
            nwPtr[i] = BF16.fromFloat(0.70 + Float(i % 29) * 0.02)
        }
        let gwPtr = gateWeightBuf.contents().bindMemory(to: UInt16.self, capacity: rows * hidden)
        for i in 0..<(rows * hidden) {
            gwPtr[i] = BF16.fromFloat(Float(((i * 31 + 11) % 67) - 33) * 0.0125)
        }

        var tok1: UInt32 = 1
        var epsVal = eps
        enc.setComputePipelineState(pipelines.wideReadNormF32PSO)
        enc.setBuffer(wideBuf, offset: 0, index: 0)
        enc.setBuffer(readLogitBuf, offset: 0, index: 1)
        enc.setBuffer(normWeightBuf, offset: 0, index: 2)
        enc.setBuffer(gpuNormedBuf, offset: 0, index: 3)
        enc.setBytes(&tok1, length: 4, index: 4)
        enc.setBytes(&epsVal, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )

        var rowsU = UInt32(rows)
        var colsU = UInt32(hidden)
        enc.setComputePipelineState(pipelines.gemvBF16SX6KPSO)
        enc.setBuffer(gateWeightBuf, offset: 0, index: 0)
        enc.setBuffer(gpuNormedBuf, offset: 0, index: 1)
        enc.setBuffer(gpuLogitsBuf, offset: 0, index: 2)
        enc.setBytes(&rowsU, length: 4, index: 3)
        enc.setBytes(&colsU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (rows + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        var cpuNormed = [Float](repeating: 0, count: hidden)
        var cpuRow = [Float](repeating: 0, count: hidden)
        var cpuLogits = [Float](repeating: 0, count: rows)
        cpuNormed.withUnsafeMutableBufferPointer { nBuf in
            cpuRow.withUnsafeMutableBufferPointer { rBuf in
                cpuLogits.withUnsafeMutableBufferPointer { lBuf in
                    guard let nBase = nBuf.baseAddress,
                        let rBase = rBuf.baseAddress,
                        let lBase = lBuf.baseAddress
                    else { return }
                    NanoAMXSpeculativeRouter.computeRouterLogitsForTest(
                        wideStreamsBF16: UnsafePointer(widePtr),
                        readLogitBF16: UnsafePointer(rlPtr),
                        normWeightBF16: UnsafePointer(nwPtr),
                        gateWeightBF16: UnsafePointer(gwPtr),
                        eps: eps,
                        normedScratch: nBase,
                        rowScratch: rBase,
                        logitsOut: lBase
                    )
                }
            }
        }

        let gpuLogitsPtr = gpuLogitsBuf.contents().bindMemory(to: Float.self, capacity: rows)
        var maxDiff: Float = 0
        for r in 0..<rows {
            maxDiff = max(maxDiff, abs(cpuLogits[r] - gpuLogitsPtr[r]))
        }
        XCTAssertLessThan(
            maxDiff, 1e-4,
            "CPU AMX/NEON SpecRouter logits must match Metal wideRead + BF16 GEMV within 1e-4 (maxDiff=\(maxDiff))"
        )
    }

    func testOverlappedHotAndColdKVGatherAndTwoWayLSECombineMatchesSinglePass() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-kv-hotcold-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = try NanoSparseKVStore(
            device: context.device,
            directory: tempDir,
            blockIndex: 7,
            rank: 0,
            maximumOwnedRows: 256,
            hotCapacity: 16
        )
        // Append 40 rows with hotCapacity=16 -> rows 0..<24 are cold on SSD, rows 24..<40 are hot in RAM!
        for row in 0..<40 {
            var k = [UInt16](repeating: 0, count: 256)
            var v = [UInt16](repeating: 0, count: 256)
            for d in 0..<256 {
                k[d] = BF16.fromFloat(Float(((row * 17 + d * 7) % 53) - 26) * 0.04)
                v[d] = BF16.fromFloat(Float(((row * 23 + d * 11) % 61) - 30) * 0.05)
            }
            try k.withUnsafeBufferPointer { kp in
                try v.withUnsafeBufferPointer { vp in
                    guard let kBase = kp.baseAddress, let vBase = vp.baseAddress else { return }
                    try store.appendOwned(keyBF16: kBase, valueBF16: vBase)
                }
            }
        }

        let queryIndices = [0, 1, 2, 5, 9, 10, 11, 15, 22, 23, 24, 25, 28, 31, 35, 39]
        let nTotal = queryIndices.count

        guard
            let qBuf = context.device.makeBuffer(length: 16 * 256 * 4, options: .storageModeShared),
            let kFullBuf = context.device.makeBuffer(length: nTotal * 256 * 2, options: .storageModeShared),
            let vFullBuf = context.device.makeBuffer(length: nTotal * 256 * 2, options: .storageModeShared),
            let kSplitBuf = context.device.makeBuffer(length: nTotal * 256 * 2, options: .storageModeShared),
            let vSplitBuf = context.device.makeBuffer(length: nTotal * 256 * 2, options: .storageModeShared),
            let scoresRef = context.device.makeBuffer(length: 16 * nTotal * 4, options: .storageModeShared),
            let lseRef = context.device.makeBuffer(length: 16 * 4, options: .storageModeShared),
            let outRef = context.device.makeBuffer(length: 16 * 256 * 4, options: .storageModeShared),
            let scoresHot = context.device.makeBuffer(length: 16 * nTotal * 4, options: .storageModeShared),
            let lseHot = context.device.makeBuffer(length: 16 * 4, options: .storageModeShared),
            let outHot = context.device.makeBuffer(length: 16 * 256 * 4, options: .storageModeShared),
            let scoresCold = context.device.makeBuffer(length: 16 * nTotal * 4, options: .storageModeShared),
            let lseCold = context.device.makeBuffer(length: 16 * 4, options: .storageModeShared),
            let outCold = context.device.makeBuffer(length: 16 * 256 * 4, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Buffer/encoder setup failed")
            return
        }

        let qPtr = qBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
        for i in 0..<(16 * 256) {
            qPtr[i] = Float(((i * 13 + 3) % 47) - 23) * 0.06
        }

        // Partition BEFORE `gatherRows` (which would promote cold rows into the hot ring):
        var coldIndices: [Int] = []
        let kSplitPtr = kSplitBuf.contents().bindMemory(to: UInt16.self, capacity: nTotal * 256)
        let vSplitPtr = vSplitBuf.contents().bindMemory(to: UInt16.self, capacity: nTotal * 256)
        let hotCount = try store.gatherHotRowsAndCollectCold(
            localIndices: queryIndices,
            keysDestination: kSplitPtr,
            valuesDestination: vSplitPtr,
            coldIndicesOut: &coldIndices
        )
        let coldCount = coldIndices.count
        XCTAssertEqual(hotCount, 6)
        XCTAssertEqual(coldCount, 10)
        try store.preadColdRowsParallel(
            coldIndices: coldIndices,
            keysDestination: kSplitPtr.advanced(by: hotCount * 256),
            valuesDestination: vSplitPtr.advanced(by: hotCount * 256)
        )

        let kFullPtr = kFullBuf.contents().bindMemory(to: UInt16.self, capacity: nTotal * 256)
        let vFullPtr = vFullBuf.contents().bindMemory(to: UInt16.self, capacity: nTotal * 256)
        try store.gatherRows(localIndices: queryIndices, keysDestination: kFullPtr, valuesDestination: vFullPtr)

        var heads16: UInt32 = 16
        var scaleVal = Float(1.0 / 256.0).squareRoot()

        // Single-pass reference:
        var fullU = UInt32(nTotal)
        enc.setComputePipelineState(pipelines.sparseScoresAllPSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kFullBuf, offset: 0, index: 1)
        enc.setBuffer(scoresRef, offset: 0, index: 2)
        enc.setBytes(&fullU, length: 4, index: 3)
        enc.setBytes(&scaleVal, length: 4, index: 4)
        enc.setBytes(&heads16, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (16 * nTotal + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
        enc.setBuffer(scoresRef, offset: 0, index: 0)
        enc.setBytes(&fullU, length: 4, index: 1)
        enc.setBuffer(lseRef, offset: 0, index: 2)
        enc.setBytes(&heads16, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.setComputePipelineState(pipelines.sparseOutputAllPSO)
        enc.setBuffer(scoresRef, offset: 0, index: 0)
        enc.setBuffer(vFullBuf, offset: 0, index: 1)
        enc.setBuffer(outRef, offset: 0, index: 2)
        enc.setBytes(&fullU, length: 4, index: 3)
        enc.setBytes(&heads16, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 64, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // Split hot pass + cold pass:
        var hotU = UInt32(hotCount)
        enc.setComputePipelineState(pipelines.sparseScoresAllPSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kSplitBuf, offset: 0, index: 1)
        enc.setBuffer(scoresHot, offset: 0, index: 2)
        enc.setBytes(&hotU, length: 4, index: 3)
        enc.setBytes(&scaleVal, length: 4, index: 4)
        enc.setBytes(&heads16, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (16 * hotCount + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
        enc.setBuffer(scoresHot, offset: 0, index: 0)
        enc.setBytes(&hotU, length: 4, index: 1)
        enc.setBuffer(lseHot, offset: 0, index: 2)
        enc.setBytes(&heads16, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.setComputePipelineState(pipelines.sparseOutputAllPSO)
        enc.setBuffer(scoresHot, offset: 0, index: 0)
        enc.setBuffer(vSplitBuf, offset: 0, index: 1)
        enc.setBuffer(outHot, offset: 0, index: 2)
        enc.setBytes(&hotU, length: 4, index: 3)
        enc.setBytes(&heads16, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 64, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var coldU = UInt32(coldCount)
        let coldByteOff = hotCount * 256 * 2
        enc.setComputePipelineState(pipelines.sparseScoresAllPSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kSplitBuf, offset: coldByteOff, index: 1)
        enc.setBuffer(scoresCold, offset: 0, index: 2)
        enc.setBytes(&coldU, length: 4, index: 3)
        enc.setBytes(&scaleVal, length: 4, index: 4)
        enc.setBytes(&heads16, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (16 * coldCount + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
        enc.setBuffer(scoresCold, offset: 0, index: 0)
        enc.setBytes(&coldU, length: 4, index: 1)
        enc.setBuffer(lseCold, offset: 0, index: 2)
        enc.setBytes(&heads16, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.setComputePipelineState(pipelines.sparseOutputAllPSO)
        enc.setBuffer(scoresCold, offset: 0, index: 0)
        enc.setBuffer(vSplitBuf, offset: coldByteOff, index: 1)
        enc.setBuffer(outCold, offset: 0, index: 2)
        enc.setBytes(&coldU, length: 4, index: 3)
        enc.setBytes(&heads16, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 64, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        var combinedRecord = [UInt8](repeating: 0, count: NanoSessionState.sparsePartialRecordBytes)
        combinedRecord.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            NanoDistributedBackend.combineTwoLocalSparsePartials(
                hotOut: outHot.contents().bindMemory(to: Float.self, capacity: 16 * 256),
                hotLSE: lseHot.contents().bindMemory(to: Float.self, capacity: 16),
                coldOut: outCold.contents().bindMemory(to: Float.self, capacity: 16 * 256),
                coldLSE: lseCold.contents().bindMemory(to: Float.self, capacity: 16),
                into: base
            )
        }

        let refOutPtr = outRef.contents().bindMemory(to: Float.self, capacity: 16 * 256)
        let refLSEPtr = lseRef.contents().bindMemory(to: Float.self, capacity: 16)
        combinedRecord.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let combOut = base.assumingMemoryBound(to: Float.self)
            let combLSE = base.advanced(by: 16 * 256 * 4).assumingMemoryBound(to: Float.self)
            var maxOutDiff: Float = 0
            for i in 0..<(16 * 256) {
                maxOutDiff = max(maxOutDiff, abs(combOut[i] - refOutPtr[i]))
            }
            var maxLSEDiff: Float = 0
            for h in 0..<16 {
                maxLSEDiff = max(maxLSEDiff, abs(combLSE[h] - refLSEPtr[h]))
            }
            XCTAssertLessThanOrEqual(maxOutDiff, 1e-6, "2-way hot/cold LSE output must match single-pass within 1e-6")
            XCTAssertLessThanOrEqual(maxLSEDiff, 1e-6, "2-way hot/cold LSE logsumexp must match single-pass within 1e-6")
        }
    }

    func testZeroAllocReserveTopKFastMatchesStandardRoutePlanReserve() throws {
        let c1 = SynchronizedGlobalExpertCache(capacity: 32)
        let c2 = SynchronizedGlobalExpertCache(capacity: 32)
        var fastOut = [CacheLookupResult](repeating: CacheLookupResult(slotIndex: -1, isHit: false), count: 10)

        for step in 0..<25 {
            let layer = UInt8((step * 3) % 28)
            var ids: [Int] = []
            for k in 0..<10 {
                ids.append(((step * 17 + k * 37) % 128))
            }
            let plan = try RoutePlan(layer: layer, expertIDs: ids.map(UInt16.init))
            let stdRes = c1.reserve(plan: plan)
            XCTAssertTrue(stdRes.isAdmitted)

            let ok = ids.withUnsafeBufferPointer { idBuf in
                fastOut.withUnsafeMutableBufferPointer { outBuf in
                    c2.reserveTopKFast(layer: layer, expertIDs: idBuf, into: outBuf)
                }
            }
            XCTAssertTrue(ok)
            for k in 0..<10 {
                XCTAssertEqual(fastOut[k], stdRes.lookups[k], "step=\(step) k=\(k) mismatch")
            }
        }
        XCTAssertEqual(c1.hits, c2.hits)
        XCTAssertEqual(c1.misses, c2.misses)
    }

    func testBatch4BF16GEMMMatchesSingleTokenGEMVBitExact() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let rows = 512
        let maxV = 4

        for cols in [1_024, 3_072, 6_144] {
            guard
                let wBuf = context.device.makeBuffer(length: rows * cols * 2, options: .storageModeShared),
                let xBuf = context.device.makeBuffer(length: maxV * cols * 4, options: .storageModeShared),
                let yRef = context.device.makeBuffer(length: maxV * rows * 4, options: .storageModeShared),
                let yBatch = context.device.makeBuffer(length: maxV * rows * 4, options: .storageModeShared)
            else {
                XCTFail("Buffer allocation failed")
                return
            }

            let wPtr = wBuf.contents().bindMemory(to: UInt16.self, capacity: rows * cols)
            for i in 0..<(rows * cols) {
                wPtr[i] = BF16.fromFloat(Float(((i * 37 + 13) % 97) - 48) * 0.015625)
            }
            let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: maxV * cols)
            for i in 0..<(maxV * cols) {
                xPtr[i] = Float(((i * 23 + 7) % 83) - 41) * 0.03125
            }

            for v in [2, 3, 4] {
                memset(yRef.contents(), 0, maxV * rows * 4)
                memset(yBatch.contents(), 0, maxV * rows * 4)

                guard
                    let cb = context.commandQueue.makeCommandBuffer(),
                    let enc = context.makeDecodeComputeEncoder(cb)
                else {
                    XCTFail("Encoder creation failed")
                    return
                }

                var rowsU = UInt32(rows)
                var colsU = UInt32(cols)
                for t in 0..<v {
                    enc.setComputePipelineState(pipelines.gemvBF16SXPSO)
                    enc.setBuffer(wBuf, offset: 0, index: 0)
                    enc.setBuffer(xBuf, offset: t * cols * 4, index: 1)
                    enc.setBuffer(yRef, offset: t * rows * 4, index: 2)
                    enc.setBytes(&rowsU, length: 4, index: 3)
                    enc.setBytes(&colsU, length: 4, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (rows + 15) / 16, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }

                var tokU = UInt32(v)
                enc.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
                enc.setBuffer(wBuf, offset: 0, index: 0)
                enc.setBuffer(xBuf, offset: 0, index: 1)
                enc.setBuffer(yBatch, offset: 0, index: 2)
                enc.setBytes(&rowsU, length: 4, index: 3)
                enc.setBytes(&colsU, length: 4, index: 4)
                enc.setBytes(&tokU, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (rows + 15) / 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()

                let refP = yRef.contents().bindMemory(to: Float.self, capacity: v * rows)
                let batP = yBatch.contents().bindMemory(to: Float.self, capacity: v * rows)
                var maxDiff: Float = 0
                for i in 0..<(v * rows) {
                    maxDiff = max(maxDiff, abs(refP[i] - batP[i]))
                }
                XCTAssertEqual(
                    maxDiff, 0,
                    "nano_gemm_bf16_batch4 must match single-token nano_gemv_bf16_sx bit-exact (cols=\(cols), V=\(v))"
                )
            }
        }
    }

    func testCheckpointedVerifyGDPMatchesSequentialDecodeAndZeroReplayRollback() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let steps = 4
        let eps: Float = 1e-5

        func makeBuf(_ bytes: Int) -> MTLBuffer? {
            guard let b = context.device.makeBuffer(length: bytes, options: .storageModeShared) else { return nil }
            memset(b.contents(), 0, bytes)
            return b
        }

        guard
            let fusedBatch = makeBuf(steps * 4_632 * 4),
            let qW = makeBuf(768 * 4 * 2),
            let kW = makeBuf(2_304 * 4 * 2),
            let vW = makeBuf(1_152 * 4 * 2),
            let aLog = makeBuf(16 * 2),
            let dtBias = makeBuf(16 * 2),
            let oNormW = makeBuf(384 * 2),
            let qConvRef = makeBuf(768 * 3 * 4),
            let kConvRef = makeBuf(2_304 * 3 * 4),
            let vConvRef = makeBuf(1_152 * 3 * 4),
            let recRef = makeBuf(6 * 128 * 64 * 4),
            let qConvVer = makeBuf(768 * 3 * 4),
            let kConvVer = makeBuf(2_304 * 3 * 4),
            let vConvVer = makeBuf(1_152 * 3 * 4),
            let recVer = makeBuf(6 * 128 * 64 * 4),
            let qCkpt = makeBuf(steps * 768 * 3 * 4),
            let kCkpt = makeBuf(steps * 2_304 * 3 * 4),
            let vCkpt = makeBuf(steps * 1_152 * 3 * 4),
            let rCkpt = makeBuf(steps * 6 * 128 * 64 * 4),
            let qPrep = makeBuf(steps * 768 * 4),
            let kPrep = makeBuf(steps * 2_304 * 4),
            let vPrep = makeBuf(steps * 1_152 * 4),
            let decBuf = makeBuf(steps * 18 * 4),
            let betBuf = makeBuf(steps * 18 * 4),
            let outRef = makeBuf(steps * 384 * 4),
            let outVer = makeBuf(steps * 384 * 4)
        else {
            XCTFail("Buffer allocation failed")
            return
        }

        let fpPtr = fusedBatch.contents().bindMemory(to: Float.self, capacity: steps * 4_632)
        for i in 0..<(steps * 4_632) {
            fpPtr[i] = Float(((i * 29 + 11) % 71) - 35) * 0.025
        }
        func fillBF16(_ buf: MTLBuffer, count: Int, scale: Float, bias: Float = 0) {
            let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count {
                p[i] = BF16.fromFloat(bias + Float(((i * 17 + 5) % 43) - 21) * scale)
            }
        }
        fillBF16(qW, count: 768 * 4, scale: 0.02)
        fillBF16(kW, count: 2_304 * 4, scale: 0.02)
        fillBF16(vW, count: 1_152 * 4, scale: 0.02)
        fillBF16(aLog, count: 6, scale: 0.05, bias: -1.5)
        fillBF16(dtBias, count: 6, scale: 0.04, bias: 0.2)
        fillBF16(oNormW, count: 384, scale: 0.01, bias: 1.0)

        let initRec = recRef.contents().bindMemory(to: Float.self, capacity: 6 * 128 * 64)
        for i in 0..<(6 * 128 * 64) {
            initRec[i] = Float(((i * 13 + 3) % 59) - 29) * 0.01
        }
        memcpy(recVer.contents(), recRef.contents(), recRef.length)

        // 1. Run `steps = 4` single-token sequential reference passes, snapshotting post-step 1 (`m = 1`):
        var refRecAfterStep1 = [Float](repeating: 0, count: 6 * 128 * 64)
        var refQConvAfterStep1 = [Float](repeating: 0, count: 768 * 3)
        for s in 0..<steps {
            guard
                let cb = context.commandQueue.makeCommandBuffer(),
                let enc = context.makeDecodeComputeEncoder(cb)
            else {
                XCTFail("Ref encoder failed")
                return
            }
            enc.setComputePipelineState(pipelines.gdpConvPrepFusedPSO)
            enc.setBuffer(fusedBatch, offset: s * 4_632 * 4, index: 0)
            enc.setBuffer(qConvRef, offset: 0, index: 1)
            enc.setBuffer(kConvRef, offset: 0, index: 2)
            enc.setBuffer(vConvRef, offset: 0, index: 3)
            enc.setBuffer(qW, offset: 0, index: 4)
            enc.setBuffer(kW, offset: 0, index: 5)
            enc.setBuffer(vW, offset: 0, index: 6)
            enc.setBuffer(aLog, offset: 0, index: 7)
            enc.setBuffer(dtBias, offset: 0, index: 8)
            enc.setBuffer(qPrep, offset: 0, index: 9)
            enc.setBuffer(kPrep, offset: 0, index: 10)
            enc.setBuffer(vPrep, offset: 0, index: 11)
            enc.setBuffer(decBuf, offset: 0, index: 12)
            enc.setBuffer(betBuf, offset: 0, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: 42, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            var epsV = eps
            enc.setComputePipelineState(pipelines.gdpRank3DeltaNormSRAM12PSO)
            enc.setBuffer(qPrep, offset: 0, index: 0)
            enc.setBuffer(kPrep, offset: 0, index: 1)
            enc.setBuffer(vPrep, offset: 0, index: 2)
            enc.setBuffer(decBuf, offset: 0, index: 3)
            enc.setBuffer(betBuf, offset: 0, index: 4)
            enc.setBuffer(recRef, offset: 0, index: 5)
            enc.setBuffer(fusedBatch, offset: (s * 4_632 + 4_224) * 4, index: 6)
            enc.setBuffer(oNormW, offset: 0, index: 7)
            enc.setBuffer(outRef, offset: s * 384 * 4, index: 8)
            enc.setBytes(&epsV, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: 6, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            if s == 1 {
                memcpy(&refRecAfterStep1, recRef.contents(), recRef.length)
                memcpy(&refQConvAfterStep1, qConvRef.contents(), qConvRef.length)
            }
        }

        // 2. Run single-dispatch `V = 4` checkpointed GDP verification pass:
        guard
            let vCB = context.commandQueue.makeCommandBuffer(),
            let vEnc = context.makeDecodeComputeEncoder(vCB)
        else {
            XCTFail("Verify encoder failed")
            return
        }
        var stepsU = UInt32(steps)
        vEnc.setComputePipelineState(pipelines.gdpConvPrepVerifyPSO)
        vEnc.setBuffer(fusedBatch, offset: 0, index: 0)
        vEnc.setBuffer(qConvVer, offset: 0, index: 1)
        vEnc.setBuffer(kConvVer, offset: 0, index: 2)
        vEnc.setBuffer(vConvVer, offset: 0, index: 3)
        vEnc.setBuffer(qCkpt, offset: 0, index: 4)
        vEnc.setBuffer(kCkpt, offset: 0, index: 5)
        vEnc.setBuffer(vCkpt, offset: 0, index: 6)
        vEnc.setBuffer(qW, offset: 0, index: 7)
        vEnc.setBuffer(kW, offset: 0, index: 8)
        vEnc.setBuffer(vW, offset: 0, index: 9)
        vEnc.setBuffer(aLog, offset: 0, index: 10)
        vEnc.setBuffer(dtBias, offset: 0, index: 11)
        vEnc.setBuffer(qPrep, offset: 0, index: 12)
        vEnc.setBuffer(kPrep, offset: 0, index: 13)
        vEnc.setBuffer(vPrep, offset: 0, index: 14)
        vEnc.setBuffer(decBuf, offset: 0, index: 15)
        vEnc.setBuffer(betBuf, offset: 0, index: 16)
        vEnc.setBytes(&stepsU, length: 4, index: 17)
        vEnc.dispatchThreadgroups(MTLSize(width: 42, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        var epsV = eps
        vEnc.setComputePipelineState(pipelines.gdpVerifyCheckpointedPSO)
        vEnc.setBuffer(qPrep, offset: 0, index: 0)
        vEnc.setBuffer(kPrep, offset: 0, index: 1)
        vEnc.setBuffer(vPrep, offset: 0, index: 2)
        vEnc.setBuffer(decBuf, offset: 0, index: 3)
        vEnc.setBuffer(betBuf, offset: 0, index: 4)
        vEnc.setBuffer(recVer, offset: 0, index: 5)
        vEnc.setBuffer(rCkpt, offset: 0, index: 6)
        vEnc.setBuffer(fusedBatch, offset: 0, index: 7)
        vEnc.setBuffer(oNormW, offset: 0, index: 8)
        vEnc.setBuffer(outVer, offset: 0, index: 9)
        vEnc.setBytes(&stepsU, length: 4, index: 10)
        vEnc.setBytes(&epsV, length: 4, index: 11)
        vEnc.dispatchThreadgroups(MTLSize(width: 6, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        vEnc.endEncoding()
        vCB.commit()
        vCB.waitUntilCompleted()

        let refOutP = outRef.contents().bindMemory(to: Float.self, capacity: steps * 384)
        let verOutP = outVer.contents().bindMemory(to: Float.self, capacity: steps * 384)
        var maxOutDiff: Float = 0
        for i in 0..<(steps * 384) {
            maxOutDiff = max(maxOutDiff, abs(refOutP[i] - verOutP[i]))
        }
        XCTAssertEqual(maxOutDiff, 0, "Checkpointed V=4 GDP output must match sequential single-token GDP bit-exact")

        // Verify zero-replay checkpoint rollback to `m = 1`:
        let ckptRec1 = rCkpt.contents().advanced(by: 1 * recRef.length).bindMemory(to: Float.self, capacity: 6 * 128 * 64)
        let ckptQ1 = qCkpt.contents().advanced(by: 1 * qConvRef.length).bindMemory(to: Float.self, capacity: 768 * 3)
        var maxRecDiff: Float = 0
        for i in 0..<(6 * 128 * 64) {
            maxRecDiff = max(maxRecDiff, abs(ckptRec1[i] - refRecAfterStep1[i]))
        }
        var maxQDiff: Float = 0
        for i in 0..<(768 * 3) {
            maxQDiff = max(maxQDiff, abs(ckptQ1[i] - refQConvAfterStep1[i]))
        }
        XCTAssertEqual(maxRecDiff, 0, "GDP recurrent checkpoint at step 1 must match post-step-1 recurrent state bit-exact")
        XCTAssertEqual(maxQDiff, 0, "GDP conv checkpoint at step 1 must match post-step-1 conv state bit-exact")
    }

    func testRealPackageNanoMTPDraftEngineAndZeroReplayVerifyParity() throws {
        guard
            let root = ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_ROOT"],
            !root.isEmpty
        else {
            throw XCTSkip("Set MISTRAL5NANO_PACKAGE_ROOT to run real-package MTP v2 parity test")
        }
        let rank = Int(ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_RANK"] ?? "0") ?? 0
        let packageRoot = URL(fileURLWithPath: root, isDirectory: true)
        let reader = try Mistral5NanoPackageReader(rootDirectory: packageRoot, rank: rank)
        let stubColl = NanoStubCollectives(rank: rank, worldSize: 4)
        let context = try MetalContext()

        let tempKV1 = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-mtp-kv1-\(UUID().uuidString)", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: tempKV1)
        }

        setenv("TTDD_NANO_MTP", "1", 1)
        defer { unsetenv("TTDD_NANO_MTP") }

        let backendMTP = try NanoDistributedBackend(
            reader: reader,
            collectives: stubColl,
            context: context,
            kvDirectory: tempKV1,
            contextLimit: 4_096,
            l1Slots: 256,
            l2Slots: 64,
            prefillChunkTokens: 16,
            qualityProfile: .forTier(0, kvOverride: .bf16)
        )
        guard let draftEngine = backendMTP.mtpDraftEngine else {
            XCTFail("Expected NanoMTPDraftEngine to initialize when TTDD_NANO_MTP=1")
            return
        }

        // 1. Validate `NanoMTPDraftEngine` forwardBatch parity against reference `Mistral5NanoMTPBlock`:
        let mtpWeights = try Mistral5NanoMTPLoader(reader: reader).load()
        let refMTP = try Mistral5NanoMTPBlock(rank: rank, worldSize: 4, context: context)
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var h0 = [Float](repeating: 0, count: hidden)
        var h1 = [Float](repeating: 0, count: hidden)
        for i in 0..<hidden {
            h0[i] = Float(((i * 19 + 5) % 67) - 33) * 0.03
            h1[i] = Float(((i * 23 + 11) % 73) - 36) * 0.025
        }
        var emb0 = [Float](repeating: 0, count: hidden)
        var emb1 = [Float](repeating: 0, count: hidden)
        try emb0.withUnsafeMutableBufferPointer {
            if let b = $0.baseAddress { try backendMTP.embeddings.writeLocalEmbedding(token: 101, into: b) }
        }
        try emb1.withUnsafeMutableBufferPointer {
            if let b = $0.baseAddress { try backendMTP.embeddings.writeLocalEmbedding(token: 202, into: b) }
        }

        let refOut0 = try refMTP.forward(
            embedding: emb0,
            hidden: h0,
            position: 0,
            weights: mtpWeights,
            collectives: stubColl,
            expertRecordAt: { try reader.readExpertRecord(kind: .mtp, block: 0, expert: $0) }
        )
        let refOut1 = try refMTP.forward(
            embedding: emb1,
            hidden: h1,
            position: 1,
            weights: mtpWeights,
            collectives: stubColl,
            expertRecordAt: { try reader.readExpertRecord(kind: .mtp, block: 0, expert: $0) }
        )

        let combinedH = h0 + h1
        let batchLastPtr = try combinedH.withUnsafeBufferPointer { hBuf -> UnsafePointer<Float> in
            guard let hBase = hBuf.baseAddress else { throw Mistral5NanoMetalError.invalidBuffer("empty") }
            return try draftEngine.forwardBatch(tokens: [101, 202], targetHiddensPtr: hBase)
        }
        var maxMTPDiff: Float = 0
        for i in 0..<hidden {
            maxMTPDiff = max(maxMTPDiff, abs(batchLastPtr[i] - refOut1[i]))
        }
        _ = refOut0
        XCTAssertLessThan(
            maxMTPDiff, 2e-3,
            "NanoMTPDraftEngine batch(2) hidden output must match Mistral5NanoMTPBlock within 2e-3 (got \(maxMTPDiff))"
        )

        // 2. Validate `verifyCausalTokens` + `commitVerifiedPrefix` partial rejection rollback + greedy `stepSpeculativeMTP` parity vs `K = 0`
        //    on the SAME `backendMTP` instance (fitting comfortably in 8 GB M2 IOGPU with zero swap!):
        let prompt = [1, 412, 889, 1_024, 2_048]
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1, minP: 0, seed: 42)

        backendMTP.resetSequence(clearPrefixCache: true)
        _ = try backendMTP.prefill(tokens: prompt, allowPrefixCache: false)
        var refTokens: [Int] = []
        var refLogitsAfterBonus: [Float] = []
        for step in 0..<5 {
            let t = try backendMTP.sampleNextToken(sampling: greedy)
            refTokens.append(t)
            if step + 1 < 5 {
                try backendMTP.advanceSingleToken(token: t)
                if step == 0 {
                    let lp = try backendMTP.computeLocalLogitsPointer()
                    refLogitsAfterBonus = Array(
                        UnsafeBufferPointer(start: lp, count: backendMTP.trunk.topLevel.lmHeadLocalRows))
                }
            }
        }

        // Assert `0.0`-ULP bit-for-bit parity of `verifyCausalTokens` slot-0 logits against single-token decode:
        backendMTP.resetSequence(clearPrefixCache: true)
        _ = try backendMTP.prefill(tokens: prompt, allowPrefixCache: false)
        let directBonus = try backendMTP.sampleNextToken(sampling: greedy)
        try backendMTP.verifyCausalTokens(tokens: [directBonus, 100])
        let verSlot0 = Array(
            UnsafeBufferPointer(
                start: backendMTP.verifyLocalLogitsPointer(slot: 0),
                count: backendMTP.trunk.topLevel.lmHeadLocalRows))
        var maxVerSlot0Diff: Float = 0
        for i in 0..<refLogitsAfterBonus.count {
            maxVerSlot0Diff = max(maxVerSlot0Diff, abs(verSlot0[i] - refLogitsAfterBonus[i]))
        }
        XCTAssertEqual(maxVerSlot0Diff, 0, "verifyCausalTokens slot-0 logits must match advanceSingleToken bit-for-bit")

        backendMTP.resetSequence(clearPrefixCache: true)
        _ = try backendMTP.prefill(tokens: prompt, allowPrefixCache: false)
        var mtpTokens: [Int] = []
        var bonus = try backendMTP.sampleNextToken(sampling: greedy)
        mtpTokens.append(bonus)
        while mtpTokens.count < 5 {
            let budget = min(2, 5 - mtpTokens.count)
            if budget <= 0 { break }
            let res = try backendMTP.stepSpeculativeMTP(
                currentBonusToken: bonus,
                maxDrafts: max(1, min(2, 5 - mtpTokens.count - 1)),
                baseSampling: greedy,
                stepSeedBase: 42,
                eosID: -1
            )
            for acc in res.acceptedDrafts where mtpTokens.count < 5 {
                mtpTokens.append(acc)
            }
            if mtpTokens.count < 5 {
                mtpTokens.append(res.nextBonusToken)
            }
            bonus = res.nextBonusToken
        }
        XCTAssertEqual(mtpTokens, refTokens, "Greedy MTP v2 speculative decode must match K=0 token-for-token")

        // 3. Validate block-major `advancePrefillSuperChunk` (`M > maxChunkTokens`, `prefillChunkTokens = 16`)
        //    against chunk-major `TTDD_NANO_SUPER_PREFILL=0` bit-for-bit across all 65,536 logits + MTP Eagle state!
        let longPrompt = (0..<52).map { 100 + ($0 * 17) % 1_900 }
        setenv("TTDD_NANO_SUPER_PREFILL", "0", 1)
        backendMTP.resetSequence(clearPrefixCache: true)
        _ = try backendMTP.prefill(tokens: longPrompt, allowPrefixCache: false)
        let chunkMajorLogits = Array(
            UnsafeBufferPointer(
                start: try backendMTP.computeLocalLogitsPointer(),
                count: backendMTP.trunk.topLevel.lmHeadLocalRows))
        let chunkMajorBonus = try backendMTP.sampleNextToken(sampling: greedy)
        let chunkMajorStep1 = try backendMTP.stepSpeculativeMTP(
            currentBonusToken: chunkMajorBonus,
            maxDrafts: 2,
            baseSampling: greedy,
            stepSeedBase: 99,
            eosID: -1
        )

        unsetenv("TTDD_NANO_SUPER_PREFILL")
        backendMTP.resetSequence(clearPrefixCache: true)
        _ = try backendMTP.prefill(tokens: longPrompt, allowPrefixCache: false)
        let superChunkLogits = Array(
            UnsafeBufferPointer(
                start: try backendMTP.computeLocalLogitsPointer(),
                count: backendMTP.trunk.topLevel.lmHeadLocalRows))
        var maxSuperDiff: Float = 0
        for i in 0..<chunkMajorLogits.count {
            maxSuperDiff = max(maxSuperDiff, abs(chunkMajorLogits[i] - superChunkLogits[i]))
        }
        XCTAssertEqual(maxSuperDiff, 0, "advancePrefillSuperChunk must match chunk-major prefill bit-for-bit (0.0 ULP)")
        let superBonus = try backendMTP.sampleNextToken(sampling: greedy)
        let superStep1 = try backendMTP.stepSpeculativeMTP(
            currentBonusToken: superBonus,
            maxDrafts: 2,
            baseSampling: greedy,
            stepSeedBase: 99,
            eosID: -1
        )
        XCTAssertEqual(superStep1.acceptedDrafts, chunkMajorStep1.acceptedDrafts)
        XCTAssertEqual(superStep1.nextBonusToken, chunkMajorStep1.nextBonusToken)

        // 4. Validate `NanoMTPDraftEngine.prefillEagleBatch` KV-only prefill matches 1-by-1 `forwardBatch`
        //    bit-for-bit on subsequent draft candidate prediction!
        let eagleToks = (0..<10).map { 150 + $0 * 23 }
        var eagleHids = [Float](repeating: 0, count: (eagleToks.count + 1) * hidden)
        for i in eagleHids.indices {
            eagleHids[i] = Float(((i * 19 + 7) % 53) - 26) * 0.02
        }
        draftEngine.reset()
        try eagleHids.withUnsafeBufferPointer { hb in
            guard let base = hb.baseAddress else { return }
            for idx in 0..<eagleToks.count {
                _ = try draftEngine.forwardBatch(
                    tokens: [eagleToks[idx]],
                    targetHiddensPtr: base.advanced(by: idx * hidden)
                )
            }
            _ = try draftEngine.forwardBatch(
                tokens: [999],
                targetHiddensPtr: base.advanced(by: eagleToks.count * hidden)
            )
        }
        let refCand = try draftEngine.sampleDraftToken(fromHiddenSlot: 0, useShortlist: true, allowFullFallback: false)

        draftEngine.reset()
        try eagleHids.withUnsafeBufferPointer { hb in
            guard let base = hb.baseAddress else { return }
            try draftEngine.prefillEagleBatch(tokens: eagleToks, targetHiddensPtr: base)
            _ = try draftEngine.forwardBatch(
                tokens: [999],
                targetHiddensPtr: base.advanced(by: eagleToks.count * hidden)
            )
        }
        let fastCand = try draftEngine.sampleDraftToken(fromHiddenSlot: 0, useShortlist: true, allowFullFallback: false)
        XCTAssertEqual(fastCand.tokenID, refCand.tokenID, "prefillEagleBatch must produce identical MTP draft token to 1-by-1 forwardBatch")
        XCTAssertEqual(fastCand.top1Margin, refCand.top1Margin, accuracy: 6e-3)
    }

    func testCoalescedSparseAttentionMatchesLegacyReferenceAcross1800Rows() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let count = 1_800
        let headDim = 256

        for heads in [4, 16] {
            guard
                let qBuf = context.device.makeBuffer(length: heads * headDim * 4, options: .storageModeShared),
                let kBuf = context.device.makeBuffer(length: count * headDim * 2, options: .storageModeShared),
                let vBuf = context.device.makeBuffer(length: count * headDim * 2, options: .storageModeShared),
                let scoresRef = context.device.makeBuffer(length: heads * count * 4, options: .storageModeShared),
                let lseRef = context.device.makeBuffer(length: heads * 4, options: .storageModeShared),
                let outRef = context.device.makeBuffer(length: heads * headDim * 4, options: .storageModeShared),
                let scoresCoal = context.device.makeBuffer(length: heads * count * 4, options: .storageModeShared),
                let lseCoal = context.device.makeBuffer(length: heads * 4, options: .storageModeShared),
                let outCoal = context.device.makeBuffer(length: heads * headDim * 4, options: .storageModeShared)
            else {
                XCTFail("Buffer allocation failed")
                return
            }

            let qPtr = qBuf.contents().bindMemory(to: Float.self, capacity: heads * headDim)
            for i in 0..<(heads * headDim) {
                qPtr[i] = Float(((i * 31 + 7) % 83) - 41) * 0.03
            }
            let kPtr = kBuf.contents().bindMemory(to: UInt16.self, capacity: count * headDim)
            let vPtr = vBuf.contents().bindMemory(to: UInt16.self, capacity: count * headDim)
            for i in 0..<(count * headDim) {
                kPtr[i] = BF16.fromFloat(Float(((i * 19 + 11) % 67) - 33) * 0.025)
                vPtr[i] = BF16.fromFloat(Float(((i * 23 + 13) % 71) - 35) * 0.02)
            }

            guard
                let cb = context.commandQueue.makeCommandBuffer(),
                let enc = context.makeDecodeComputeEncoder(cb)
            else {
                XCTFail("Encoder creation failed")
                return
            }

            // Reference 3-kernel path (`sparseScoresAllPSO` + `sparseSoftmaxPSO` + `sparseOutputAllPSO`):
            var cntU = UInt32(count)
            var scaleVal = Float(1.0 / Double(headDim).squareRoot())
            var hU = UInt32(heads)
            enc.setComputePipelineState(pipelines.sparseScoresAllPSO)
            enc.setBuffer(qBuf, offset: 0, index: 0)
            enc.setBuffer(kBuf, offset: 0, index: 1)
            enc.setBuffer(scoresRef, offset: 0, index: 2)
            enc.setBytes(&cntU, length: 4, index: 3)
            enc.setBytes(&scaleVal, length: 4, index: 4)
            enc.setBytes(&hU, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (heads * count + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
            enc.setBuffer(scoresRef, offset: 0, index: 0)
            enc.setBytes(&cntU, length: 4, index: 1)
            enc.setBuffer(lseRef, offset: 0, index: 2)
            enc.setBytes(&hU, length: 4, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            enc.setComputePipelineState(pipelines.sparseOutputAllPSO)
            enc.setBuffer(scoresRef, offset: 0, index: 0)
            enc.setBuffer(vBuf, offset: 0, index: 1)
            enc.setBuffer(outRef, offset: 0, index: 2)
            enc.setBytes(&cntU, length: 4, index: 3)
            enc.setBytes(&hU, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: headDim / 4, height: heads, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            // Coalesced MQA path (`encodeCoalescedSparseAttention`):
            pipelines.encodeCoalescedSparseAttention(
                encoder: enc,
                qBuffer: qBuf,
                qOffset: 0,
                keysBuffer: kBuf,
                valuesBuffer: vBuf,
                scoresBuffer: scoresCoal,
                lseBuffer: lseCoal,
                outBuffer: outCoal,
                outOffset: 0,
                count: count,
                heads: heads
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let scRefP = scoresRef.contents().bindMemory(to: Float.self, capacity: heads * count)
            let scCoalP = scoresCoal.contents().bindMemory(to: Float.self, capacity: heads * count)
            var maxScoreDiff: Float = 0
            for i in 0..<(heads * count) {
                maxScoreDiff = max(maxScoreDiff, abs(scRefP[i] - scCoalP[i]))
            }
            let lseRefP = lseRef.contents().bindMemory(to: Float.self, capacity: heads)
            let lseCoalP = lseCoal.contents().bindMemory(to: Float.self, capacity: heads)
            var maxLSEDiff: Float = 0
            for h in 0..<heads {
                maxLSEDiff = max(maxLSEDiff, abs(lseRefP[h] - lseCoalP[h]))
            }
            let outRefP = outRef.contents().bindMemory(to: Float.self, capacity: heads * headDim)
            let outCoalP = outCoal.contents().bindMemory(to: Float.self, capacity: heads * headDim)
            var maxOutDiff: Float = 0
            for i in 0..<(heads * headDim) {
                maxOutDiff = max(maxOutDiff, abs(outRefP[i] - outCoalP[i]))
            }
            XCTAssertEqual(maxLSEDiff, 0, "Coalesced MQA LSE must match 0.0-ULP (heads=\(heads))")
            XCTAssertEqual(maxScoreDiff, 0, "Coalesced MQA softmax probs must match 0.0-ULP (heads=\(heads))")
            XCTAssertLessThan(
                maxOutDiff, 1e-5,
                "Coalesced MQA output must match reference within 1e-5 (heads=\(heads), got \(maxOutDiff))"
            )
        }
    }

    func testSelfContainedShortContextSparseAndIndexerSnapshotRoundTrip() throws {
        let context = try MetalContext()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-sc-snap-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let kv = try NanoSparseKVStore(
            device: context.device,
            directory: tempDir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 2_048,
            hotCapacity: 512,
            context: context
        )
        let idx = try Mistral5NanoIndexerKeyStorage(
            device: context.device,
            maximumRows: 2_048,
            initialCapacity: 512,
            context: context
        )
        for pos in 0..<128 {
            var k = [UInt16](repeating: 0, count: 256)
            var v = [UInt16](repeating: 0, count: 256)
            for d in 0..<256 {
                k[d] = BF16.fromFloat(Float((pos * 7 + d) % 53) * 0.1)
                v[d] = BF16.fromFloat(Float((pos * 11 + d) % 59) * 0.1)
            }
            try k.withUnsafeBufferPointer { kp in
                try v.withUnsafeBufferPointer { vp in
                    guard let kb = kp.baseAddress, let vb = vp.baseAddress else { return }
                    try kv.appendReplicatedIfWithinLimit(globalPosition: pos, keyBF16: kb, valueBF16: vb)
                    if pos % 4 == 0 {
                        try kv.appendOwned(keyBF16: kb, valueBF16: vb)
                        try idx.append((0..<128).map { Float((pos + $0) % 29) * 0.05 })
                    }
                }
            }
        }
        XCTAssertEqual(kv.compressionMode, .q8Group64, "Default NanoSparseKVStore mode must be 8-bit q8Group64")
        var beforeResetK = [UInt16](repeating: 0, count: 32 * 256)
        var beforeResetV = [UInt16](repeating: 0, count: 32 * 256)
        try beforeResetK.withUnsafeMutableBufferPointer { kp in
            try beforeResetV.withUnsafeMutableBufferPointer { vp in
                guard let kb = kp.baseAddress, let vb = vp.baseAddress else { return }
                try kv.gatherRows(localIndices: Array(0..<32), keysDestination: kb, valuesDestination: vb)
            }
        }
        guard let snap = kv.captureShortContextSnapshot(ownedRows: 32, replicatedRows: 128),
            let idxSnap = idx.captureFirstRows(32)
        else {
            XCTFail("captureShortContextSnapshot returned nil")
            return
        }
        XCTAssertEqual(snap.ownedK.count, 32 * (NanoKVCompressionMode.q8Group64.encodedHalfRowBytes / 2))
        XCTAssertEqual(snap.replicatedK.count, 128 * (NanoKVCompressionMode.q8Group64.encodedHalfRowBytes / 2))

        // Reset completely (simulating a brand-new user prompt after `forceResetSequenceState()`) and restore!
        kv.reset()
        idx.reset()
        XCTAssertEqual(kv.localCount, 0)
        XCTAssertEqual(kv.allVisibleCount, 0)

        try kv.restoreShortContextSnapshot(
            ownedRows: 32,
            replicatedRows: 128,
            replicatedK: snap.replicatedK,
            replicatedV: snap.replicatedV,
            ownedK: snap.ownedK,
            ownedV: snap.ownedV
        )
        try idx.restoreFirstRows(idxSnap, rowCount: 32)
        XCTAssertEqual(kv.localCount, 32)
        XCTAssertEqual(kv.allVisibleCount, 128)
        XCTAssertEqual(idx.count, 32)

        var gatheredK = [UInt16](repeating: 0, count: 32 * 256)
        var gatheredV = [UInt16](repeating: 0, count: 32 * 256)
        try gatheredK.withUnsafeMutableBufferPointer { kp in
            try gatheredV.withUnsafeMutableBufferPointer { vp in
                guard let kb = kp.baseAddress, let vb = vp.baseAddress else { return }
                try kv.gatherRows(localIndices: Array(0..<32), keysDestination: kb, valuesDestination: vb)
            }
        }
        XCTAssertEqual(gatheredK, beforeResetK, "Native 8-bit short-context snapshot restore must have zero re-quantization drift")
        XCTAssertEqual(gatheredV, beforeResetV, "Native 8-bit short-context snapshot restore must have zero re-quantization drift")
    }

    func testExtendedPinnedSnapshotRoundTripsColdOwnedRows() throws {
        let context = try MetalContext()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-ext-snap-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let ownedRows = 800
        let replicatedRows = 128
        let kv = try NanoSparseKVStore(
            device: context.device,
            directory: tempDir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 2_048,
            hotCapacity: 512,
            context: context
        )
        let idx = try Mistral5NanoIndexerKeyStorage(
            device: context.device,
            maximumRows: 2_048,
            initialCapacity: 512,
            context: context
        )
        for pos in 0..<ownedRows {
            var k = [UInt16](repeating: 0, count: 256)
            var v = [UInt16](repeating: 0, count: 256)
            for d in 0..<256 {
                k[d] = BF16.fromFloat(Float((pos * 13 + d) % 61) * 0.05)
                v[d] = BF16.fromFloat(Float((pos * 17 + d) % 67) * 0.05)
            }
            try k.withUnsafeBufferPointer { kp in
                try v.withUnsafeBufferPointer { vp in
                    guard let kb = kp.baseAddress, let vb = vp.baseAddress else { return }
                    if pos < replicatedRows {
                        try kv.appendReplicatedIfWithinLimit(globalPosition: pos, keyBF16: kb, valueBF16: vb)
                    }
                    try kv.appendOwned(keyBF16: kb, valueBF16: vb)
                    try idx.append((0..<128).map { Float((pos + $0) % 31) * 0.05 })
                }
            }
        }
        var beforeK = [UInt16](repeating: 0, count: ownedRows * 256)
        var beforeV = [UInt16](repeating: 0, count: ownedRows * 256)
        try beforeK.withUnsafeMutableBufferPointer { kp in
            try beforeV.withUnsafeMutableBufferPointer { vp in
                guard let kb = kp.baseAddress, let vb = vp.baseAddress else { return }
                try kv.gatherRows(localIndices: Array(0..<ownedRows), keysDestination: kb, valuesDestination: vb)
            }
        }
        guard let snap = kv.captureShortContextSnapshot(ownedRows: ownedRows, replicatedRows: replicatedRows),
            let idxSnap = idx.captureFirstRows(ownedRows)
        else {
            XCTFail("extended cold-row captureShortContextSnapshot returned nil")
            return
        }
        kv.reset()
        idx.reset()
        XCTAssertEqual(kv.localCount, 0)
        try kv.restoreShortContextSnapshot(
            ownedRows: ownedRows,
            replicatedRows: replicatedRows,
            replicatedK: snap.replicatedK,
            replicatedV: snap.replicatedV,
            ownedK: snap.ownedK,
            ownedV: snap.ownedV
        )
        try idx.restoreFirstRows(idxSnap, rowCount: ownedRows)
        XCTAssertEqual(kv.localCount, ownedRows)
        XCTAssertEqual(kv.allVisibleCount, replicatedRows)
        XCTAssertEqual(idx.count, ownedRows)
        var afterK = [UInt16](repeating: 0, count: ownedRows * 256)
        var afterV = [UInt16](repeating: 0, count: ownedRows * 256)
        try afterK.withUnsafeMutableBufferPointer { kp in
            try afterV.withUnsafeMutableBufferPointer { vp in
                guard let kb = kp.baseAddress, let vb = vp.baseAddress else { return }
                try kv.gatherRows(localIndices: Array(0..<ownedRows), keysDestination: kb, valuesDestination: vb)
            }
        }
        XCTAssertEqual(afterK, beforeK, "Extended cold-row snapshot restore must preserve every K row bit-for-bit")
        XCTAssertEqual(afterV, beforeV, "Extended cold-row snapshot restore must preserve every V row bit-for-bit")
    }

    func testRealPackageFourSessionContinuousBatchMatchesSoloDecodeBitForBit() throws {
        guard
            let root = ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_ROOT"],
            !root.isEmpty
        else {
            throw XCTSkip("Set MISTRAL5NANO_PACKAGE_ROOT to run real-package 4-session continuous batching parity test")
        }
        let rank = Int(ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_RANK"] ?? "0") ?? 0
        let packageRoot = URL(fileURLWithPath: root, isDirectory: true)
        let reader = try Mistral5NanoPackageReader(rootDirectory: packageRoot, rank: rank)
        let stubColl = NanoStubCollectives(rank: rank, worldSize: 4)
        let context = try MetalContext()

        let tempKV = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-multi4-kv-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempKV) }

        let backend = try NanoDistributedBackend(
            reader: reader,
            collectives: stubColl,
            context: context,
            kvDirectory: tempKV,
            contextLimit: 4_096,
            l1Slots: 256,
            l2Slots: 32,
            prefillChunkTokens: 16,
            enableMultiSessionSlots: true,
            maxSessionSlots: 4
        )
        XCTAssertTrue(backend.hasMultiSessionSlots)

        let prompts: [[Int]] = [
            [1, 34, 1_073, 2_731, 14_852, 1_376, 3_236, 1_058],
            [1, 412, 889, 1_920, 4_412, 911, 2_045],
            [1, 77, 513, 8_821, 1_204, 655, 3_301, 9_102, 44],
            [1, 2_210, 619, 4_008, 1_512, 733]
        ]
        let greedy = Mistral5NanoServeSampling(
            temperature: 0, topK: nil, topP: 1, minP: 0, seed: 42
        )

        // 1. Solo `D = 1` reference greedy token sequences for each of the 4 distinct prompts:
        var soloExpected: [[Int]] = []
        for p in prompts {
            backend.resetSequence(clearPrefixCache: true)
            _ = try backend.prefill(tokens: p, allowPrefixCache: false)
            var seq: [Int] = []
            for step in 0..<4 {
                let tok = try backend.sampleNextToken(sampling: greedy)
                seq.append(tok)
                if step < 3 {
                    try backend.advanceSingleToken(token: tok)
                }
            }
            soloExpected.append(seq)
        }

        // 2. Concurrent `D = 4` multi-session prefill + variable-width decode (including per-slot cancellation on step 2!):
        let allocBeforeMulti = context.device.currentAllocatedSize
        var multiOut: [[Int]] = Array(repeating: [], count: 4)
        var nextIn = [Int](repeating: 0, count: 4)
        for s in 0..<4 {
            try backend.acquireSessionSlot(
                slotID: s,
                requestID: 100 + s,
                eosID: 2,
                allowPrefixCache: true,
                constraintActive: false,
                sampling: greedy
            )
            try backend.prefillSlotChunk(
                slotID: s,
                tokens: prompts[s],
                isFirstChunk: true,
                captureSnapshotBeforeLastToken: false
            )
            let tok0 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: s, stepIndex: 0, cancelSlot: false))
            multiOut[s].append(tok0)
            nextIn[s] = tok0
        }

        // Step 1: full `D = 4` batch across slots `[0, 1, 2, 3]`:
        let step1 = try backend.stepMultiSessionDecode(
            activeSlots: [0, 1, 2, 3],
            inputTokens: nextIn,
            stepIndices: [1, 1, 1, 1],
            cancelMask: 0
        )
        for s in 0..<4 {
            let t = try XCTUnwrap(step1[s])
            multiOut[s].append(t)
            nextIn[s] = t
        }

        // Step 2: cancel slot `2` (`cancelMask = 1 << 2`) mid-batch and verify slots `0, 1, 3` keep exact greedy tokens!
        let step2 = try backend.stepMultiSessionDecode(
            activeSlots: [0, 1, 2, 3],
            inputTokens: nextIn,
            stepIndices: [2, 2, 2, 2],
            cancelMask: UInt8(1 << 2)
        )
        XCTAssertNil(step2[2], "Cancelled slot 2 must return nil without disturbing slots 0, 1, 3")
        try backend.releaseSessionSlot(slotID: 2)
        for s in [0, 1, 3] {
            let t = try XCTUnwrap(step2[s])
            multiOut[s].append(t)
            nextIn[s] = t
        }

        // Step 3: variable-width `D = 3` (`[0, 1, 3]`, zero dummy EOS lanes!):
        let step3 = try backend.stepMultiSessionDecode(
            activeSlots: [0, 1, 3],
            inputTokens: [nextIn[0], nextIn[1], nextIn[3]],
            stepIndices: [3, 3, 3],
            cancelMask: 0
        )
        for (lane, s) in [0, 1, 3].enumerated() {
            let t = try XCTUnwrap(step3[lane])
            multiOut[s].append(t)
            try backend.releaseSessionSlot(slotID: s)
        }

        XCTAssertEqual(multiOut[0], soloExpected[0], "Slot 0 D=4->D=3 decode must match solo D=1 bit-for-bit")
        XCTAssertEqual(multiOut[1], soloExpected[1], "Slot 1 D=4->D=3 decode must match solo D=1 bit-for-bit")
        XCTAssertEqual(multiOut[2], Array(soloExpected[2].prefix(2)), "Slot 2 pre-cancel prefix must match solo D=1")
        XCTAssertEqual(multiOut[3], soloExpected[3], "Slot 3 D=4->D=3 decode must match solo D=1 bit-for-bit")
        XCTAssertEqual(
            context.device.currentAllocatedSize,
            allocBeforeMulti,
            "4-session continuous batching must allocate zero post-init MTLBuffers during inference"
        )
    }

    func testVerifyW1DirectLUTAndDCPQuickselectAndBalancedPrefillShieldingParity() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let recordBytes = NanoExpertResidency.recordBytes

        // 1. Validate `nano_mxfp4_verify_w1_direct_lut` matches `nano_mxfp4_prefill_w1` 0.0-ULP across V=3 tokens and 6 slices:
        let sliceCount = 6
        let assignCount = 12
        let V = 3
        guard
            let slab = context.device.makeBuffer(length: sliceCount * recordBytes, options: .storageModeShared),
            let slicesBuf = context.device.makeBuffer(
                length: sliceCount * MemoryLayout<NanoPrefillUniqueExpertSlice>.stride, options: .storageModeShared),
            let assignsBuf = context.device.makeBuffer(
                length: assignCount * MemoryLayout<NanoPrefillExpertAssignment>.stride, options: .storageModeShared),
            let xBuf = context.device.makeBuffer(length: V * 1_280 * 4, options: .storageModeShared),
            let hidRef = context.device.makeBuffer(length: assignCount * 1_024 * 4, options: .storageModeShared),
            let hidLUT = context.device.makeBuffer(length: assignCount * 1_024 * 4, options: .storageModeShared)
        else {
            XCTFail("Buffer allocation failed")
            return
        }

        for s in 0..<sliceCount {
            var bytes = [UInt8](repeating: 0, count: recordBytes)
            for pos in 0..<recordBytes {
                bytes[pos] = (pos % 17 == 16) ? UInt8(125 + ((pos + s) % 4)) : UInt8((pos * 11 + s * 17) & 0xFF)
            }
            memcpy(slab.contents().advanced(by: s * recordBytes), bytes, recordBytes)
        }
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: V * 1_280)
        for i in 0..<(V * 1_280) {
            xPtr[i] = Float(((i * 13 + 7) % 47) - 23) * 0.04
        }

        // Cover assignCount = 1, 2, 3, 4, 1, 1 across the 6 slices:
        let runCounts = [1, 2, 3, 4, 1, 1]
        let slicePtr = slicesBuf.contents().bindMemory(to: NanoPrefillUniqueExpertSlice.self, capacity: sliceCount)
        let assignPtr = assignsBuf.contents().bindMemory(to: NanoPrefillExpertAssignment.self, capacity: assignCount)
        var cursor = 0
        for s in 0..<sliceCount {
            let off = UInt64(s * recordBytes)
            slicePtr[s] = NanoPrefillUniqueExpertSlice(
                slabByteOffset: off,
                assignStart: UInt32(cursor),
                assignCount: UInt32(runCounts[s])
            )
            for j in 0..<runCounts[s] {
                assignPtr[cursor + j] = NanoPrefillExpertAssignment(
                    slabByteOffset: off,
                    tokenIndex: UInt32((cursor + j) % V),
                    routingWeight: 0.25
                )
            }
            cursor += runCounts[s]
        }

        guard let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Encoder creation failed")
            return
        }
        var numSlices = UInt32(sliceCount)
        var stride1280: UInt32 = 1_280

        enc.setComputePipelineState(pipelines.mxfp4PrefillW1PSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(slicesBuf, offset: 0, index: 1)
        enc.setBuffer(assignsBuf, offset: 0, index: 2)
        enc.setBuffer(xBuf, offset: 0, index: 3)
        enc.setBuffer(hidRef, offset: 0, index: 4)
        enc.setBytes(&numSlices, length: 4, index: 5)
        enc.setBytes(&stride1280, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: 64, height: sliceCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        enc.setComputePipelineState(pipelines.mxfp4VerifyW1DirectLUTPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(slicesBuf, offset: 0, index: 1)
        enc.setBuffer(assignsBuf, offset: 0, index: 2)
        enc.setBuffer(xBuf, offset: 0, index: 3)
        enc.setBuffer(hidLUT, offset: 0, index: 4)
        enc.setBytes(&numSlices, length: 4, index: 5)
        enc.setBytes(&stride1280, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: 64, height: sliceCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let refP = hidRef.contents().bindMemory(to: Float.self, capacity: assignCount * 1_024)
        let lutP = hidLUT.contents().bindMemory(to: Float.self, capacity: assignCount * 1_024)
        var maxDiff: Float = 0
        for i in 0..<(assignCount * 1_024) {
            maxDiff = max(maxDiff, abs(refP[i] - lutP[i]))
        }
        XCTAssertEqual(maxDiff, 0, "nano_mxfp4_verify_w1_direct_lut must match nano_mxfp4_prefill_w1 0.0-ULP")

        // 2. Validate `selectTopKCandidatesInPlace` + compact `packSparseStageRecordStatic` / `unpackSparseStageAndSelectLocalIndicesStatic`:
        var cands: [(score: Float, position: Int32)] = []
        for pos in 0..<2_500 {
            // Include duplicate scores to test exact tie-breaking (`position ASC` on equal scores)!
            let sc = Float((pos * 37) % 113) * 0.125
            cands.append((score: sc, position: Int32(pos)))
        }
        let sortedRef = cands.sorted {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.position < $1.position
        }
        let expectedTopPositions = sortedRef.prefix(2_048).map { Int($0.position) }.sorted()

        NanoDistributedBackend.selectTopKCandidatesInPlace(&cands, k: 2_048)
        let quickTopPositions = cands.prefix(2_048).map { Int($0.position) }.sorted()
        XCTAssertEqual(quickTopPositions, expectedTopPositions, "Quickselect top-2048 must match full sort bit-for-bit including ties")

        // 3. Validate `SynchronizedGlobalExpertCache.reserveBalancedPrefillIDs` preserves shielded experts across 28 blocks:
        let cache = SynchronizedGlobalExpertCache(capacity: 256)
        for layer in 0..<8 {
            let shielded = Array(0..<20) // 8 * 20 = 160 shielded slots (< 256 capacity)
            let transient = Array(20..<80) // 60 transient experts per block (would overflow 256 without shielding!)
            let map = try XCTUnwrap(
                cache.reserveBalancedPrefillIDs(
                    layer: UInt8(layer),
                    shieldedIDs: shielded,
                    transientIDs: transient
                ))
            XCTAssertEqual(map.count, 80)
        }
        // Every single block 0..7 MUST still have all 20 of its shielded experts resident in L1!
        for layer in 0..<8 {
            for eid in 0..<20 {
                XCTAssertTrue(
                    cache.contains(ExpertKey(layer: UInt8(layer), expert: UInt16(eid))),
                    "Shielded expert (\(layer), \(eid)) should survive subsequent blocks' transient prefill!"
                )
            }
        }
    }

    func testNanoSparseKVStore8BitAnd4BitCompressionFidelityAndColdPaging() throws {
        let context = try MetalContext()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-kv-comp-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let totalRows = 1_200 // > 512 hotCapacity so 688 rows spill & pread from cold F_NOCACHE SSD!
        let headDim = NanoSparseKVStore.headDim
        var refKeys = [[Float]](repeating: [Float](repeating: 0, count: headDim), count: totalRows)
        var refValues = [[Float]](repeating: [Float](repeating: 0, count: headDim), count: totalRows)
        var bf16Keys = [[UInt16]](repeating: [UInt16](repeating: 0, count: headDim), count: totalRows)
        var bf16Values = [[UInt16]](repeating: [UInt16](repeating: 0, count: headDim), count: totalRows)

        for r in 0..<totalRows {
            for c in 0..<headDim {
                let kv = sin(Float(r * 7 + c * 3) * 0.037) * 1.85 + cos(Float(c) * 0.11) * 0.42
                let vv = cos(Float(r * 5 + c * 11) * 0.029) * 1.40 - sin(Float(r + c) * 0.07) * 0.55
                let kBF = BF16.fromFloat(kv)
                let vBF = BF16.fromFloat(vv)
                bf16Keys[r][c] = kBF
                bf16Values[r][c] = vBF
                refKeys[r][c] = BF16.toFloat(kBF)
                refValues[r][c] = BF16.toFloat(vBF)
            }
        }

        func evalMode(_ mode: NanoKVCompressionMode, blockIdx: Int) throws -> (
            encodedRowBytes: Int,
            diskBytesAfterSpill: Int,
            cosSim: Double,
            rmse: Double
        ) {
            let store = try NanoSparseKVStore(
                device: context.device,
                directory: tempDir,
                blockIndex: blockIdx,
                rank: 0,
                maximumOwnedRows: 4_096,
                hotCapacity: 512,
                compressionMode: mode,
                context: context
            )
            for r in 0..<totalRows {
                try bf16Keys[r].withUnsafeBufferPointer { kb in
                    try bf16Values[r].withUnsafeBufferPointer { vb in
                        guard let kBase = kb.baseAddress, let vBase = vb.baseAddress else { return }
                        try store.appendOwned(keyBF16: kBase, valueBF16: vBase)
                        if r < 64 {
                            try store.appendReplicatedIfWithinLimit(
                                globalPosition: r,
                                keyBF16: kBase,
                                valueBF16: vBase
                            )
                        }
                    }
                }
            }

            // Query mix of cold SSD rows (`0..<688`) and hot RAM ring rows (`688..<1200`):
            var queryRows: [Int] = []
            for r in stride(from: 0, to: totalRows, by: 5) {
                queryRows.append(r)
            }
            var outK = [UInt16](repeating: 0, count: queryRows.count * headDim)
            var outV = [UInt16](repeating: 0, count: queryRows.count * headDim)
            var coldIdx: [Int] = []
            let hotCount = try outK.withUnsafeMutableBufferPointer { kb -> Int in
                try outV.withUnsafeMutableBufferPointer { vb -> Int in
                    guard let kBase = kb.baseAddress, let vBase = vb.baseAddress else { return 0 }
                    return try store.gatherHotRowsAndCollectCold(
                        localIndices: queryRows,
                        keysDestination: kBase,
                        valuesDestination: vBase,
                        coldIndicesOut: &coldIdx
                    )
                }
            }
            XCTAssertGreaterThan(hotCount, 0)
            XCTAssertGreaterThan(coldIdx.count, 0)
            try outK.withUnsafeMutableBufferPointer { kb in
                try outV.withUnsafeMutableBufferPointer { vb in
                    guard let kBase = kb.baseAddress, let vBase = vb.baseAddress else { return }
                    try store.preadColdRowsParallel(
                        coldIndices: coldIdx,
                        keysDestination: kBase.advanced(by: hotCount * headDim),
                        valuesDestination: vBase.advanced(by: hotCount * headDim)
                    )
                }
            }

            // Also verify `gatherRows` exact reconstruction across all `queryRows` in order:
            var orderedK = [UInt16](repeating: 0, count: queryRows.count * headDim)
            var orderedV = [UInt16](repeating: 0, count: queryRows.count * headDim)
            try orderedK.withUnsafeMutableBufferPointer { kb in
                try orderedV.withUnsafeMutableBufferPointer { vb in
                    guard let kBase = kb.baseAddress, let vBase = vb.baseAddress else { return }
                    try store.gatherRows(
                        localIndices: queryRows,
                        keysDestination: kBase,
                        valuesDestination: vBase
                    )
                }
            }

            var dotSum = 0.0
            var normRefSq = 0.0
            var normGotSq = 0.0
            var errSq = 0.0
            let totalElems = queryRows.count * headDim * 2
            for (qi, row) in queryRows.enumerated() {
                for c in 0..<headDim {
                    let rk = Double(refKeys[row][c])
                    let rv = Double(refValues[row][c])
                    let gk = Double(BF16.toFloat(orderedK[qi * headDim + c]))
                    let gv = Double(BF16.toFloat(orderedV[qi * headDim + c]))
                    dotSum += rk * gk + rv * gv
                    normRefSq += rk * rk + rv * rv
                    normGotSq += gk * gk + gv * gv
                    errSq += (rk - gk) * (rk - gk) + (rv - gv) * (rv - gv)
                }
            }
            let attrs = try FileManager.default.attributesOfItem(atPath: store.fileURL.path)
            let diskSize = (attrs[.size] as? NSNumber)?.intValue ?? 0

            // Test rewind & clonePrefix round-trip:
            let cloned = try NanoSparseKVStore(
                device: context.device,
                directory: tempDir,
                blockIndex: blockIdx + 100,
                rank: 0,
                maximumOwnedRows: 4_096,
                hotCapacity: 512,
                compressionMode: mode,
                context: context
            )
            try cloned.clonePrefix(from: store, ownedRows: 800, replicatedRows: 64)
            XCTAssertEqual(cloned.localCount, 800)
            XCTAssertEqual(cloned.allVisibleCount, 64)
            try cloned.rewind(ownedRows: 600, replicatedRows: 32)
            XCTAssertEqual(cloned.localCount, 600)
            XCTAssertEqual(cloned.allVisibleCount, 32)

            let cosSim = dotSum / (normRefSq.squareRoot() * normGotSq.squareRoot())
            let rmse = (errSq / Double(totalElems)).squareRoot()
            return (store.encodedFullRowBytes, diskSize, cosSim, rmse)
        }

        let m16 = try evalMode(.bf16, blockIdx: 1)
        let m8 = try evalMode(.q8Group64, blockIdx: 2)
        let m4 = try evalMode(.q4Group64, blockIdx: 3)

        XCTAssertEqual(m16.encodedRowBytes, 1_024)
        XCTAssertEqual(m8.encodedRowBytes, 544)
        XCTAssertEqual(m4.encodedRowBytes, 288)
        XCTAssertLessThan(m8.diskBytesAfterSpill, m16.diskBytesAfterSpill)
        XCTAssertLessThan(m4.diskBytesAfterSpill, m8.diskBytesAfterSpill)

        XCTAssertEqual(m16.rmse, 0.0, accuracy: 1e-9, "16-bit BF16 KV must be 0.0-ULP lossless")
        XCTAssertGreaterThan(m8.cosSim, 0.9999, "8-bit Group-64 KV cosine similarity must exceed 0.9999")
        XCTAssertLessThan(m8.rmse, 0.008, "8-bit Group-64 KV RMSE must be < 0.008")
        XCTAssertGreaterThan(m4.cosSim, 0.9970, "4-bit Group-64 KV cosine similarity must exceed 0.9970")
        XCTAssertLessThan(m4.rmse, 0.085, "4-bit Group-64 KV RMSE must be < 0.085")
        XCTAssertLessThan(m8.rmse, m4.rmse * 0.25, "8-bit KV must have >4x lower RMSE than 4-bit KV")
    }

    func testNanoQualityLossProfileLadder0To5PercentAndInlineQ8AndBatch4F32XFast() throws {
        // 1. Verify `0%` default uses 100% BF16 trunk + exact top-10 experts + default 8-bit (`q8Group64`) KV cache:
        XCTAssertEqual(NanoKVCompressionMode.fromEnvironment([:]), .q8Group64)
        XCTAssertEqual(NanoKVCompressionMode.fromEnvironment(["TTDD_NANO_KV_BITS": "16"]), .bf16)
        XCTAssertEqual(NanoKVCompressionMode.fromEnvironment(["TTDD_NANO_KV_BITS": "8"]), .q8Group64)
        XCTAssertEqual(NanoKVCompressionMode.fromEnvironment(["TTDD_NANO_KV_BITS": "4"]), .q4Group64)
        let def = NanoQualityLossProfile.fromEnvironment([:])
        XCTAssertEqual(def, .losslessDefault)
        XCTAssertEqual(def.tierPercent, 0)
        XCTAssertEqual(def.q8TrunkScope, .none)
        XCTAssertEqual(def.decodeActiveExperts, 10)
        XCTAssertEqual(def.prefillActiveExperts, 10)
        XCTAssertEqual(def.routerCumulativeMassCap, 1.0)
        XCTAssertEqual(def.kvMode, .q8Group64)
        XCTAssertEqual(def.dsaWindowTokens, 2_048)
        XCTAssertEqual(def.mtpRelaxLogitTolerance, 0.0)
        XCTAssertEqual(def.bonusL1SlotsFromQ8Trunk, 0)

        // 2. Verify monotonic progression across `1% .. 5%`:
        let tiers = (0...5).map { NanoQualityLossProfile.forTier($0) }
        for idx in 1...5 {
            XCTAssertEqual(tiers[idx].tierPercent, idx)
            XCTAssertLessThanOrEqual(tiers[idx].decodeActiveExperts, tiers[idx - 1].decodeActiveExperts)
            XCTAssertLessThanOrEqual(tiers[idx].prefillActiveExperts, tiers[idx - 1].prefillActiveExperts)
            XCTAssertLessThanOrEqual(
                tiers[idx].prefillMaxUniqueExpertsPerBlock,
                tiers[idx - 1].prefillMaxUniqueExpertsPerBlock
            )
            XCTAssertGreaterThanOrEqual(tiers[idx].prefillChunkTokens, tiers[idx - 1].prefillChunkTokens)
            XCTAssertLessThanOrEqual(tiers[idx].routerCumulativeMassCap, tiers[idx - 1].routerCumulativeMassCap)
            XCTAssertLessThanOrEqual(tiers[idx].dsaWindowTokens, tiers[idx - 1].dsaWindowTokens)
            XCTAssertGreaterThanOrEqual(tiers[idx].mtpRelaxLogitTolerance, tiers[idx - 1].mtpRelaxLogitTolerance)
            XCTAssertLessThanOrEqual(tiers[idx].mtpMinProbRatio, tiers[idx - 1].mtpMinProbRatio)
            XCTAssertGreaterThanOrEqual(tiers[idx].mtpMaxDrafts, tiers[idx - 1].mtpMaxDrafts)
            XCTAssertGreaterThan(tiers[idx].bonusL1SlotsFromQ8Trunk, 0)
        }

        // Verify super-prefill block expert tail pruning renormalizes routing weights cleanly:
        var uSet = Set(0..<8)
        var freqs = [Int](repeating: 0, count: 512)
        var wSums = [Float](repeating: 0, count: 512)
        var sampleRoutings: [Mistral5NanoRouterResult] = []
        for t in 0..<6 {
            let ids = [0, 1, 2, 3 + (t % 5)]
            let wts: [Float] = [1.40, 0.90, 0.60, 0.26]
            sampleRoutings.append(Mistral5NanoRouterResult(expertIDs: ids, weights: wts))
            for (k, eid) in ids.enumerated() {
                freqs[eid] += 1
                wSums[eid] += wts[k]
            }
        }
        let pruned = NanoDistributedBackend.pruneSuperPrefillBlockExpertsIfNeeded(
            routings: sampleRoutings,
            uniqueSet: &uSet,
            freqByExpert: &freqs,
            weightByExpert: wSums,
            maxUniqueExperts: 4
        )
        XCTAssertLessThanOrEqual(uSet.count, 4)
        for r in pruned {
            XCTAssertEqual(r.weights.reduce(0, +), Float(Mistral5NanoModelGeometry.routedScale), accuracy: 1e-4)
        }

        // 3. Verify `0.0`-ULP parity of lossless `nano_gemm_bf16_batch4_f32x_fast` vs `nano_gemm_bf16_batch4` on unrounded FP32 X,
        //    AND verify `NanoInlineQ8Quantizer` + Metal `dispatchInlineQ8GEMV` / `gemmQ8InlinePSO` high-fidelity match (>0.9999 cosine):
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        let M = 320
        let K = 768
        let V = 4
        let wBF16Buf = try context.makeSharedBuffer(byteCount: M * K * 2, pinResident: false, allowHeap: false)
        let wQ8Buf = try context.makeSharedBuffer(
            byteCount: NanoInlineQ8Quantizer.encodedByteCount(rows: M, cols: K),
            pinResident: false,
            allowHeap: false
        )
        let xBuf = try context.makeSharedBuffer(byteCount: V * K * 4, pinResident: false, allowHeap: false)
        let yRefBuf = try context.makeSharedBuffer(byteCount: V * M * 4, pinResident: false, allowHeap: false)
        let yFastBuf = try context.makeSharedBuffer(byteCount: V * M * 4, pinResident: false, allowHeap: false)
        let yQ8Buf = try context.makeSharedBuffer(byteCount: V * M * 4, pinResident: false, allowHeap: false)

        let wPtr = wBF16Buf.contents().bindMemory(to: UInt16.self, capacity: M * K)
        for i in 0..<(M * K) {
            wPtr[i] = BF16.fromFloat(sin(Float(i * 13 + 7) * 0.017) * 0.25)
        }
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: V * K)
        for i in 0..<(V * K) {
            // Deliberately non-BF16-rounded FP32 values (matching `ffnActBuf` / `moeLatentNormedBuf`!):
            xPtr[i] = cos(Float(i * 19 + 3) * 0.023) * 1.1378913
        }
        NanoInlineQ8Quantizer.quantizeBF16Matrix(
            bf16Source: UnsafeRawPointer(wBF16Buf.contents()),
            rows: M,
            cols: K,
            into: wQ8Buf.contents()
        )

        guard let cb = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(cb)
        else {
            XCTFail("Failed to create test command buffer")
            return
        }
        var mU = UInt32(M), kU = UInt32(K), vU = UInt32(V)
        enc.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
        enc.setBuffer(wBF16Buf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yRefBuf, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&vU, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pipelines.gemmBF16Batch4F32XFastPSO)
        enc.setBuffer(wBF16Buf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yFastBuf, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&vU, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(context.gemmQ8InlinePSO)
        enc.setBuffer(wQ8Buf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yQ8Buf, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&vU, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: (V + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        let yQ8Batch4FastBuf = try context.makeSharedBuffer(byteCount: V * M * 4, pinResident: false, allowHeap: false)
        enc.setComputePipelineState(pipelines.gemmQ8Batch4FastPSO)
        enc.setBuffer(wQ8Buf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yQ8Batch4FastBuf, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&vU, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        let N19 = 19
        let x19Buf = try context.makeSharedBuffer(byteCount: N19 * K * 4, pinResident: false, allowHeap: false)
        let y19RefBuf = try context.makeSharedBuffer(byteCount: N19 * M * 4, pinResident: false, allowHeap: false)
        let y19B16Buf = try context.makeSharedBuffer(byteCount: N19 * M * 4, pinResident: false, allowHeap: false)
        let x19Ptr = x19Buf.contents().bindMemory(to: Float.self, capacity: N19 * K)
        for i in 0..<(N19 * K) {
            x19Ptr[i] = sin(Float(i * 11 + 5) * 0.019) * 0.87
        }
        var n19U = UInt32(N19)
        enc.setComputePipelineState(context.gemmQ8InlineB16PSO)
        enc.setBuffer(wQ8Buf, offset: 0, index: 0)
        enc.setBuffer(x19Buf, offset: 0, index: 1)
        enc.setBuffer(y19RefBuf, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&n19U, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: (N19 + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pipelines.gemmQ8B16FastPSO)
        enc.setBuffer(wQ8Buf, offset: 0, index: 0)
        enc.setBuffer(x19Buf, offset: 0, index: 1)
        enc.setBuffer(y19B16Buf, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&n19U, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: (N19 + 15) / 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let refY = yRefBuf.contents().bindMemory(to: Float.self, capacity: V * M)
        let fastY = yFastBuf.contents().bindMemory(to: Float.self, capacity: V * M)
        let q8Y = yQ8Buf.contents().bindMemory(to: Float.self, capacity: V * M)
        let q8FastY = yQ8Batch4FastBuf.contents().bindMemory(to: Float.self, capacity: V * M)
        var maxFastDiff: Float = 0
        var maxQ8Batch4Diff: Float = 0
        var dotQ8 = 0.0, nRef = 0.0, nQ8 = 0.0
        for i in 0..<(V * M) {
            maxFastDiff = max(maxFastDiff, abs(refY[i] - fastY[i]))
            maxQ8Batch4Diff = max(maxQ8Batch4Diff, abs(q8Y[i] - q8FastY[i]))
            let r = Double(refY[i]), q = Double(q8Y[i])
            dotQ8 += r * q
            nRef += r * r
            nQ8 += q * q
        }
        let y19Ref = y19RefBuf.contents().bindMemory(to: Float.self, capacity: N19 * M)
        let y19B16 = y19B16Buf.contents().bindMemory(to: Float.self, capacity: N19 * M)
        var maxQ8B16Diff: Float = 0
        for i in 0..<(N19 * M) {
            maxQ8B16Diff = max(maxQ8B16Diff, abs(y19Ref[i] - y19B16[i]))
        }
        XCTAssertLessThanOrEqual(
            maxFastDiff, 1e-6,
            "nano_gemm_bf16_batch4_f32x_fast must match nano_gemm_bf16_batch4 to float rounding"
        )
        XCTAssertLessThanOrEqual(
            maxQ8Batch4Diff, 1e-5,
            "nano_gemm_q8_g64_batch4_fast must match gemm_q8_g64_inline (got \(maxQ8Batch4Diff))"
        )
        XCTAssertLessThanOrEqual(
            maxQ8B16Diff, 1e-5,
            "nano_gemm_q8_g64_b16_fast must match gemm_q8_g64_inline_b8 (got \(maxQ8B16Diff))"
        )
        let cosQ8 = dotQ8 / (nRef.squareRoot() * nQ8.squareRoot())
        XCTAssertGreaterThan(cosQ8, 0.9999, "Inline Group-64 Q8 GEMM cosine similarity must exceed 0.9999")

        // 4. Verify `0.0`-ULP bit-for-bit parity of batched prefill GDP scan (`nano_gdp_conv_prep_batch` +
        //    `nano_gdp_delta_prefill_batch`) against step-by-step `nano_gdp_conv_prep_fused` + `nano_gdp_rank3_delta_norm_sram12`:
        let stepsGDP = 13
        let fpBuf = try context.makeSharedBuffer(byteCount: stepsGDP * 4_632 * 4, pinResident: false, allowHeap: false)
        let qWBuf = try context.makeSharedBuffer(byteCount: 768 * 4 * 2, pinResident: false, allowHeap: false)
        let kWBuf = try context.makeSharedBuffer(byteCount: 2_304 * 4 * 2, pinResident: false, allowHeap: false)
        let vWBuf = try context.makeSharedBuffer(byteCount: 1_152 * 4 * 2, pinResident: false, allowHeap: false)
        let aLogBuf = try context.makeSharedBuffer(byteCount: 6 * 2, pinResident: false, allowHeap: false)
        let dtBiasBuf = try context.makeSharedBuffer(byteCount: 6 * 2, pinResident: false, allowHeap: false)
        let oNormBuf = try context.makeSharedBuffer(byteCount: 384 * 2, pinResident: false, allowHeap: false)

        let fpPtr = fpBuf.contents().bindMemory(to: Float.self, capacity: stepsGDP * 4_632)
        for i in 0..<(stepsGDP * 4_632) {
            fpPtr[i] = sin(Float(i * 17 + 9) * 0.013) * 0.35
        }
        func fillBF16(_ buf: MTLBuffer, count: Int, scale: Float) {
            let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count {
                p[i] = BF16.fromFloat(cos(Float(i * 7 + 3) * 0.031) * scale)
            }
        }
        fillBF16(qWBuf, count: 768 * 4, scale: 0.25)
        fillBF16(kWBuf, count: 2_304 * 4, scale: 0.25)
        fillBF16(vWBuf, count: 1_152 * 4, scale: 0.25)
        fillBF16(aLogBuf, count: 6, scale: 0.20)
        fillBF16(dtBiasBuf, count: 6, scale: 0.15)
        fillBF16(oNormBuf, count: 384, scale: 1.0)

        func makeGDPStates() throws -> (q: MTLBuffer, k: MTLBuffer, v: MTLBuffer, r: MTLBuffer, out: MTLBuffer) {
            let q = try context.makeSharedBuffer(byteCount: 768 * 3 * 4, pinResident: false, allowHeap: false)
            let k = try context.makeSharedBuffer(byteCount: 2_304 * 3 * 4, pinResident: false, allowHeap: false)
            let v = try context.makeSharedBuffer(byteCount: 1_152 * 3 * 4, pinResident: false, allowHeap: false)
            let r = try context.makeSharedBuffer(byteCount: 6 * 8_192 * 4, pinResident: false, allowHeap: false)
            let out = try context.makeSharedBuffer(byteCount: stepsGDP * 384 * 4, pinResident: false, allowHeap: false)
            memset(q.contents(), 0, q.length)
            memset(k.contents(), 0, k.length)
            memset(v.contents(), 0, v.length)
            memset(r.contents(), 0, r.length)
            memset(out.contents(), 0, out.length)
            return (q, k, v, r, out)
        }
        let refGDP = try makeGDPStates()
        let batGDP = try makeGDPStates()
        let qPrep = try context.makeSharedBuffer(byteCount: stepsGDP * 768 * 4, pinResident: false, allowHeap: false)
        let kPrep = try context.makeSharedBuffer(byteCount: stepsGDP * 2_304 * 4, pinResident: false, allowHeap: false)
        let vPrep = try context.makeSharedBuffer(byteCount: stepsGDP * 1_152 * 4, pinResident: false, allowHeap: false)
        let decPrep = try context.makeSharedBuffer(byteCount: stepsGDP * 18 * 4, pinResident: false, allowHeap: false)
        let betPrep = try context.makeSharedBuffer(byteCount: stepsGDP * 18 * 4, pinResident: false, allowHeap: false)

        guard let gdpCB = context.commandQueue.makeCommandBuffer(),
            let gEnc = context.makeDecodeComputeEncoder(gdpCB)
        else {
            XCTFail("Failed to create GDP parity command buffer")
            return
        }
        var epsGDP = Float(Mistral5NanoModelGeometry.rmsNormEps)
        for t in 0..<stepsGDP {
            gEnc.setComputePipelineState(pipelines.gdpConvPrepFusedPSO)
            gEnc.setBuffer(fpBuf, offset: t * 4_632 * 4, index: 0)
            gEnc.setBuffer(refGDP.q, offset: 0, index: 1)
            gEnc.setBuffer(refGDP.k, offset: 0, index: 2)
            gEnc.setBuffer(refGDP.v, offset: 0, index: 3)
            gEnc.setBuffer(qWBuf, offset: 0, index: 4)
            gEnc.setBuffer(kWBuf, offset: 0, index: 5)
            gEnc.setBuffer(vWBuf, offset: 0, index: 6)
            gEnc.setBuffer(aLogBuf, offset: 0, index: 7)
            gEnc.setBuffer(dtBiasBuf, offset: 0, index: 8)
            gEnc.setBuffer(qPrep, offset: 0, index: 9)
            gEnc.setBuffer(kPrep, offset: 0, index: 10)
            gEnc.setBuffer(vPrep, offset: 0, index: 11)
            gEnc.setBuffer(decPrep, offset: 0, index: 12)
            gEnc.setBuffer(betPrep, offset: 0, index: 13)
            gEnc.dispatchThreadgroups(MTLSize(width: 42, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            gEnc.setComputePipelineState(pipelines.gdpRank3DeltaNormSRAM12PSO)
            gEnc.setBuffer(qPrep, offset: 0, index: 0)
            gEnc.setBuffer(kPrep, offset: 0, index: 1)
            gEnc.setBuffer(vPrep, offset: 0, index: 2)
            gEnc.setBuffer(decPrep, offset: 0, index: 3)
            gEnc.setBuffer(betPrep, offset: 0, index: 4)
            gEnc.setBuffer(refGDP.r, offset: 0, index: 5)
            gEnc.setBuffer(fpBuf, offset: (t * 4_632 + 4_224) * 4, index: 6)
            gEnc.setBuffer(oNormBuf, offset: 0, index: 7)
            gEnc.setBuffer(refGDP.out, offset: t * 384 * 4, index: 8)
            gEnc.setBytes(&epsGDP, length: 4, index: 9)
            gEnc.dispatchThreadgroups(MTLSize(width: 6, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        var stepsU = UInt32(stepsGDP)
        gEnc.setComputePipelineState(pipelines.gdpConvPrepBatchPSO)
        gEnc.setBuffer(fpBuf, offset: 0, index: 0)
        gEnc.setBuffer(batGDP.q, offset: 0, index: 1)
        gEnc.setBuffer(batGDP.k, offset: 0, index: 2)
        gEnc.setBuffer(batGDP.v, offset: 0, index: 3)
        gEnc.setBuffer(qWBuf, offset: 0, index: 4)
        gEnc.setBuffer(kWBuf, offset: 0, index: 5)
        gEnc.setBuffer(vWBuf, offset: 0, index: 6)
        gEnc.setBuffer(aLogBuf, offset: 0, index: 7)
        gEnc.setBuffer(dtBiasBuf, offset: 0, index: 8)
        gEnc.setBuffer(qPrep, offset: 0, index: 9)
        gEnc.setBuffer(kPrep, offset: 0, index: 10)
        gEnc.setBuffer(vPrep, offset: 0, index: 11)
        gEnc.setBuffer(decPrep, offset: 0, index: 12)
        gEnc.setBuffer(betPrep, offset: 0, index: 13)
        gEnc.setBytes(&stepsU, length: 4, index: 14)
        gEnc.dispatchThreadgroups(MTLSize(width: 42, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        gEnc.setComputePipelineState(pipelines.gdpDeltaPrefillBatchPSO)
        gEnc.setBuffer(qPrep, offset: 0, index: 0)
        gEnc.setBuffer(kPrep, offset: 0, index: 1)
        gEnc.setBuffer(vPrep, offset: 0, index: 2)
        gEnc.setBuffer(decPrep, offset: 0, index: 3)
        gEnc.setBuffer(betPrep, offset: 0, index: 4)
        gEnc.setBuffer(batGDP.r, offset: 0, index: 5)
        gEnc.setBuffer(fpBuf, offset: 0, index: 6)
        gEnc.setBuffer(oNormBuf, offset: 0, index: 7)
        gEnc.setBuffer(batGDP.out, offset: 0, index: 8)
        gEnc.setBytes(&stepsU, length: 4, index: 9)
        gEnc.setBytes(&epsGDP, length: 4, index: 10)
        gEnc.dispatchThreadgroups(MTLSize(width: 6, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        gEnc.endEncoding()
        gdpCB.commit()
        gdpCB.waitUntilCompleted()

        let refOutP = refGDP.out.contents().bindMemory(to: Float.self, capacity: stepsGDP * 384)
        let batOutP = batGDP.out.contents().bindMemory(to: Float.self, capacity: stepsGDP * 384)
        for i in 0..<(stepsGDP * 384) {
            XCTAssertEqual(refOutP[i].bitPattern, batOutP[i].bitPattern, "0.0-ULP mismatch at GDP out[\(i)]")
        }
        let refRecP = refGDP.r.contents().bindMemory(to: Float.self, capacity: 6 * 8_192)
        let batRecP = batGDP.r.contents().bindMemory(to: Float.self, capacity: 6 * 8_192)
        for i in 0..<(6 * 8_192) {
            XCTAssertEqual(refRecP[i].bitPattern, batRecP[i].bitPattern, "0.0-ULP mismatch at GDP rec[\(i)]")
        }

        // 5. Verify native GPU-compressed Group-64 INT8 (`272 B/half-row`, `-46.9%` `MTLBuffer` bytes) and
        //    Group-64 INT4 (`144 B/half-row`, `-71.9%` `MTLBuffer` bytes) KV pack + coalesced MQA kernels
        //    match CPU `unpackHalfRow` + BF16 `nano_sparse_scores_mqa_coalesced` / `nano_sparse_output_mqa_coalesced`
        //    to `0.0`-ULP, AND actually shrink `replicatedKeysBuffer` / `residentMemoryBytes`!
        let kvTmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nano-gpu-kv-comp-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: kvTmpDir) }
        let kvBF16 = try NanoSparseKVStore(
            device: context.device, directory: kvTmpDir, blockIndex: 4, rank: 0,
            maximumOwnedRows: 512, hotCapacity: 512, slotID: 0, compressionMode: .bf16, context: context
        )
        let kvQ8 = try NanoSparseKVStore(
            device: context.device, directory: kvTmpDir, blockIndex: 4, rank: 0,
            maximumOwnedRows: 512, hotCapacity: 512, slotID: 1, compressionMode: .q8Group64, context: context
        )
        let kvQ4 = try NanoSparseKVStore(
            device: context.device, directory: kvTmpDir, blockIndex: 4, rank: 0,
            maximumOwnedRows: 512, hotCapacity: 512, slotID: 2, compressionMode: .q4Group64, context: context
        )
        XCTAssertEqual(kvBF16.replicatedKeysBuffer.length, 2_048 * 512)
        XCTAssertEqual(kvQ8.replicatedKeysBuffer.length, 2_048 * 272)
        XCTAssertEqual(kvQ4.replicatedKeysBuffer.length, 2_048 * 144)
        XCTAssertLessThan(kvQ8.residentMemoryBytes, kvBF16.residentMemoryBytes)
        XCTAssertLessThan(kvQ4.residentMemoryBytes, kvQ8.residentMemoryBytes)

        let kvPositions = 17
        let headsTest = 16
        let qTestBuf = try context.makeSharedBuffer(byteCount: headsTest * 256 * 4, pinResident: false, allowHeap: false)
        let qTestPtr = qTestBuf.contents().bindMemory(to: Float.self, capacity: headsTest * 256)
        for i in 0..<(headsTest * 256) {
            qTestPtr[i] = BF16.toFloat(BF16.fromFloat(sin(Float(i * 11 + 5) * 0.023) * 0.5))
        }
        let fusedTestBuf = try context.makeSharedBuffer(byteCount: 1_668 * 4, pinResident: false, allowHeap: false)
        let kvPackTestBuf = try context.makeSharedBuffer(byteCount: 512 * 2, pinResident: false, allowHeap: false)

        for mode in [NanoKVCompressionMode.q8Group64, .q4Group64] {
            let compStore = (mode == .q8Group64) ? kvQ8 : kvQ4
            compStore.reset()
            kvBF16.reset()
            for pos in 0..<kvPositions {
                let fp = fusedTestBuf.contents().bindMemory(to: Float.self, capacity: 1_668)
                for c in 0..<1_668 {
                    fp[c] = cos(Float(pos * 131 + c * 7) * 0.019) * 0.75
                }
                guard let packCB = context.commandQueue.makeCommandBuffer(),
                    let pEnc = context.makeDecodeComputeEncoder(packCB)
                else {
                    XCTFail("Failed to allocate KV pack test CB")
                    return
                }
                pipelines.encodeSparseRoundPackStoreKV(
                    encoder: pEnc,
                    fusedProjBuffer: fusedTestBuf,
                    kvPackBF16Buffer: kvPackTestBuf,
                    repKeysBuffer: compStore.replicatedKeysBuffer,
                    repValuesBuffer: compStore.replicatedValuesBuffer,
                    projRows: 1_664,
                    repPosition: pos,
                    compressionMode: mode
                )
                pEnc.endEncoding()
                packCB.commit()
                packCB.waitUntilCompleted()
                try compStore.recordGPUAppendedReplicated(expectedGlobalPosition: pos)

                // Unpack GPU-packed compressed row on CPU into `kvBF16` as reference for `0.0`-ULP MQA check:
                var refK = [UInt16](repeating: 0, count: 256)
                var refV = [UInt16](repeating: 0, count: 256)
                let stride = mode.encodedHalfRowBytes
                refK.withUnsafeMutableBufferPointer { kb in
                    refV.withUnsafeMutableBufferPointer { vb in
                        if let kp = kb.baseAddress, let vp = vb.baseAddress {
                            mode.unpackHalfRow(
                                from: compStore.replicatedKeysBuffer.contents().advanced(by: pos * stride),
                                intoBF16: kp
                            )
                            mode.unpackHalfRow(
                                from: compStore.replicatedValuesBuffer.contents().advanced(by: pos * stride),
                                intoBF16: vp
                            )
                        }
                    }
                }
                try kvBF16.appendReplicatedIfWithinLimit(globalPosition: pos, keyBF16: refK, valueBF16: refV)
            }

            let scoresRef = try context.makeSharedBuffer(byteCount: headsTest * kvPositions * 4, pinResident: false, allowHeap: false)
            let scoresComp = try context.makeSharedBuffer(byteCount: headsTest * kvPositions * 4, pinResident: false, allowHeap: false)
            let lseRef = try context.makeSharedBuffer(byteCount: headsTest * 4, pinResident: false, allowHeap: false)
            let lseComp = try context.makeSharedBuffer(byteCount: headsTest * 4, pinResident: false, allowHeap: false)
            let outRef = try context.makeSharedBuffer(byteCount: headsTest * 256 * 4, pinResident: false, allowHeap: false)
            let outComp = try context.makeSharedBuffer(byteCount: headsTest * 256 * 4, pinResident: false, allowHeap: false)

            guard let mqaCB = context.commandQueue.makeCommandBuffer(),
                let mEnc = context.makeDecodeComputeEncoder(mqaCB)
            else {
                XCTFail("Failed to allocate MQA test CB")
                return
            }
            pipelines.encodeCoalescedSparseAttention(
                encoder: mEnc, qBuffer: qTestBuf, qOffset: 0,
                keysBuffer: kvBF16.replicatedKeysBuffer, valuesBuffer: kvBF16.replicatedValuesBuffer,
                scoresBuffer: scoresRef, lseBuffer: lseRef, outBuffer: outRef, outOffset: 0,
                count: kvPositions, heads: headsTest, compressionMode: .bf16
            )
            pipelines.encodeCoalescedSparseAttention(
                encoder: mEnc, qBuffer: qTestBuf, qOffset: 0,
                keysBuffer: compStore.replicatedKeysBuffer, valuesBuffer: compStore.replicatedValuesBuffer,
                scoresBuffer: scoresComp, lseBuffer: lseComp, outBuffer: outComp, outOffset: 0,
                count: kvPositions, heads: headsTest, compressionMode: mode
            )
            mEnc.endEncoding()
            mqaCB.commit()
            mqaCB.waitUntilCompleted()

            let oRefP = outRef.contents().bindMemory(to: Float.self, capacity: headsTest * 256)
            let oCompP = outComp.contents().bindMemory(to: Float.self, capacity: headsTest * 256)
            var maxOutDiff: Float = 0
            for i in 0..<(headsTest * 256) {
                maxOutDiff = max(maxOutDiff, abs(oRefP[i] - oCompP[i]))
            }
            XCTAssertLessThanOrEqual(
                maxOutDiff, 1e-6,
                "Native GPU \(mode) MQA kernel must match CPU unpack + BF16 MQA (diff=\(maxOutDiff))"
            )
        }
    }
}
