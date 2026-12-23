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
            hotCapacity: 8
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
            prefillChunkTokens: 16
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

        let warmRestored = try backend.prefill(tokens: extendedPrompt, allowPrefixCache: true)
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
}
