import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoIndexerWeights: Sendable {
    public let qInputNormWeight: Data
    public let qInputNormBias: Data
    public let wqB: Data
    public let wk: Data
    public let kNormWeight: Data
    public let kNormBias: Data
    public let weightsProj: Data

    public init(
        qInputNormWeight: Data, qInputNormBias: Data, wqB: Data,
        wk: Data, kNormWeight: Data, kNormBias: Data, weightsProj: Data
    ) {
        self.qInputNormWeight = qInputNormWeight
        self.qInputNormBias = qInputNormBias
        self.wqB = wqB
        self.wk = wk
        self.kNormWeight = kNormWeight
        self.kNormBias = kNormBias
        self.weightsProj = weightsProj
    }
}

public struct Mistral5NanoIndexerPreparation: Equatable, Sendable {
    /// [4, 128] BF16-rounded query.
    public let query: [Float]
    /// [128] BF16-rounded LayerNormed key.
    public let key: [Float]
    /// [4] scaled head weights.
    public let weights: [Float]
}

/// Mistral DSA indexer: local projections, key normalization, score generation
/// and exact top-k selection. The key cache is supplied by the caller.
public final class Mistral5NanoIndexer {
    private let context: MetalContext
    private let linear: Mistral5NanoBF16LinearKernel
    private let layerNorm: Mistral5NanoLayerNormKernel
    private let bf16Round: Mistral5NanoBF16RoundKernel
    private let scorePipeline: MTLComputePipelineState
    private let scorePipelineQ8: MTLComputePipelineState
    private let packPipelineQ8: MTLComputePipelineState
    private var scratch: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let library: MTLLibrary
        do {
            library = try resolved.device.makeLibrary(
                source: Self.scoreShaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        guard let function = library.makeFunction(name: "indexer_scores"),
            let functionQ8 = library.makeFunction(name: "indexer_scores_q8"),
            let functionPackQ8 = library.makeFunction(name: "indexer_q8_pack_f32")
        else {
            throw Mistral5NanoMetalError.missingFunction("indexer_scores")
        }
        self.context = resolved
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.layerNorm = try Mistral5NanoLayerNormKernel(context: resolved)
        self.bf16Round = try Mistral5NanoBF16RoundKernel(context: resolved)
        self.scorePipeline = try resolved.device.makeComputePipelineState(
            function: function)
        self.scorePipelineQ8 = try resolved.device.makeComputePipelineState(
            function: functionQ8)
        self.packPipelineQ8 = try resolved.device.makeComputePipelineState(
            function: functionPackQ8)
    }

    public func prepare(
        hidden: [Float], weights: Mistral5NanoIndexerWeights
    ) throws -> Mistral5NanoIndexerPreparation {
        let command = try linear.makeCommandBuffer()
        let buffers = try encodePrepare(
            hidden: hidden, weights: weights, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "indexer prepare command failed")
        }
        return readPreparation(
            query: buffers.query, key: buffers.key,
            weights: buffers.weights)
    }

    private func scratchBuffer(_ key: String, length: Int) throws -> MTLBuffer {
        if let cached = scratch[key], cached.length >= length { return cached }
        guard let buffer = context.device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate persistent indexer scratch")
        }
        scratch[key] = buffer
        return buffer
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        _ = values.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, values.count * 4)
        }
    }

    public func encodePrepare(
        hidden: [Float], weights: Mistral5NanoIndexerWeights,
        command: MTLCommandBuffer
    ) throws -> (query: MTLBuffer, key: MTLBuffer, weights: MTLBuffer) {
        guard hidden.count == Mistral5NanoModelGeometry.hiddenSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer input must have 3072 elements")
        }
        let hiddenBuffer = try scratchBuffer(
            "prepare.hidden", length: hidden.count * 4)
        upload(hidden, into: hiddenBuffer)
        let normalizedBuffer = try layerNorm.encodeNorm(
            inputBuffer: hiddenBuffer, dimension: hidden.count,
            weightBF16: weights.qInputNormWeight,
            biasBF16: weights.qInputNormBias, eps: 1e-6,
            command: command)
        let queryBuffer = try scratchBuffer(
            "prepare.query", length: 512 * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.wqB, inputBuffer: normalizedBuffer,
            outputBuffer: queryBuffer, rows: 512, columns: hidden.count,
            command: command)
        let keyBuffer = try scratchBuffer(
            "prepare.key", length: 128 * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.wk, inputBuffer: hiddenBuffer,
            outputBuffer: keyBuffer, rows: 128, columns: hidden.count,
            command: command)
        let rawWeightsBuffer = try scratchBuffer(
            "prepare.rawWeights", length: 4 * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.weightsProj, inputBuffer: hiddenBuffer,
            outputBuffer: rawWeightsBuffer, rows: 4, columns: hidden.count,
            command: command)
        let queryRoundedBuffer = try scratchBuffer(
            "prepare.queryRounded", length: 512 * MemoryLayout<Float>.stride)
        try bf16Round.encode(
            input: queryBuffer, output: queryRoundedBuffer,
            count: 512, command: command)
        let keyRoundedBuffer = try scratchBuffer(
            "prepare.keyRounded", length: 128 * MemoryLayout<Float>.stride)
        try bf16Round.encode(
            input: keyBuffer, output: keyRoundedBuffer,
            count: 128, command: command)
        let weightsRoundedBuffer = try scratchBuffer(
            "prepare.weightsRounded", length: 4 * MemoryLayout<Float>.stride)
        try bf16Round.encode(
            input: rawWeightsBuffer, output: weightsRoundedBuffer,
            count: 4, command: command)
        let scaledWeightsBuffer = try scratchBuffer(
            "prepare.scaledWeights", length: 4 * MemoryLayout<Float>.stride)
        try bf16Round.encodeScale(
            input: weightsRoundedBuffer, output: scaledWeightsBuffer,
            scale: Float(1.0 / (128.0 * 4.0).squareRoot()),
            count: 4, command: command)
        let normalizedKeyBuffer = try layerNorm.encodeNorm(
            inputBuffer: keyRoundedBuffer, dimension: 128,
            weightBF16: weights.kNormWeight,
            biasBF16: weights.kNormBias, eps: 1e-6,
            command: command)
        return (queryRoundedBuffer, normalizedKeyBuffer, scaledWeightsBuffer)
    }

    public func readPreparation(
        query: MTLBuffer, key: MTLBuffer, weights: MTLBuffer
    ) -> Mistral5NanoIndexerPreparation {
        return Mistral5NanoIndexerPreparation(
            query: readFloats(query, count: 512),
            key: readFloats(key, count: 128),
            weights: readFloats(weights, count: 4))
    }

    public func prepareKey(
        hidden: [Float], weights: Mistral5NanoIndexerWeights
    ) throws -> [Float] {
        let command = try linear.makeCommandBuffer()
        let buffer = try encodeKey(
            hidden: hidden, weights: weights, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "indexer key command failed")
        }
        return readFloats(buffer, count: 128)
    }

    public func encodeKey(
        hidden: [Float], weights: Mistral5NanoIndexerWeights,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        guard hidden.count == Mistral5NanoModelGeometry.hiddenSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer input must have 3072 elements")
        }
        let hiddenBuffer = try scratchBuffer(
            "key.hidden", length: hidden.count * 4)
        upload(hidden, into: hiddenBuffer)
        let keyBuffer = try scratchBuffer(
            "key.key", length: 128 * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.wk, inputBuffer: hiddenBuffer,
            outputBuffer: keyBuffer, rows: 128, columns: hidden.count,
            command: command)
        let roundedKeyBuffer = try scratchBuffer(
            "key.rounded", length: 128 * MemoryLayout<Float>.stride)
        try bf16Round.encode(
            input: keyBuffer, output: roundedKeyBuffer,
            count: 128, command: command)
        let normalizedKeyBuffer = try layerNorm.encodeNorm(
            inputBuffer: roundedKeyBuffer, dimension: 128,
            weightBF16: weights.kNormWeight,
            biasBF16: weights.kNormBias, eps: 1e-6,
            command: command)
        return normalizedKeyBuffer
    }

    public func readKey(_ buffer: MTLBuffer) -> [Float] {
        readFloats(buffer, count: 128)
    }

    public func scores(
        query: [Float], weights: [Float],
        keyCacheBF16: Data, keyCount: Int
    ) throws -> [Float] {
        guard query.count == 512, weights.count == 4, keyCount > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer score inputs")
        }
        guard keyCacheBF16.count == keyCount * 128 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key cache has \(keyCacheBF16.count) bytes, expected \(keyCount * 256)")
        }
        return try scores(
            query: query, weights: weights,
            keyBuffer: makeBuffer(keyCacheBF16), keyCount: keyCount)
    }

    public func scores(
        query: [Float], weights: [Float],
        keyBuffer: MTLBuffer, keyCount: Int
    ) throws -> [Float] {
        let scoresBuffer = try scoreBuffer(
            query: query, weights: weights,
            keyBuffer: keyBuffer, keyCount: keyCount)
        let pointer = scoresBuffer.contents().bindMemory(
            to: Float.self, capacity: keyCount)
        return Array(UnsafeBufferPointer(start: pointer, count: keyCount))
    }

    private func scoreBuffer(
        query: [Float], weights: [Float],
        keyBuffer: MTLBuffer, keyCount: Int
    ) throws -> MTLBuffer {
        guard query.count == 512, weights.count == 4, keyCount > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer score inputs")
        }
        guard keyBuffer.length >= keyCount * 128 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key buffer is smaller than keyCount")
        }
        let queryBuffer = makeBuffer(query)
        let weightsBuffer = makeBuffer(weights)
        guard let scoresBuffer = context.device.makeBuffer(
            length: keyCount * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate indexer score buffers")
        }
        var count = UInt32(keyCount)
        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(queryBuffer, offset: 0, index: 0)
        encoder.setBuffer(keyBuffer, offset: 0, index: 1)
        encoder.setBuffer(weightsBuffer, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (keyCount + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "indexer score command failed")
        }
        return scoresBuffer
    }

    public func selectTopK(
        query: [Float], weights: [Float],
        keyCacheBF16: Data, keyCount: Int, topK: Int = 2048
    ) throws -> [Int] {
        guard topK > 0, topK <= keyCount else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer top-k budget")
        }
        let scoreValues = try scores(
            query: query, weights: weights,
            keyCacheBF16: keyCacheBF16, keyCount: keyCount)
        return try selectTopK(
            scores: scoreValues, keyCount: keyCount, topK: topK)
    }

    public func selectTopK(
        scores scoreValues: [Float], keyCount: Int, topK: Int
    ) throws -> [Int] {
        guard topK > 0, topK <= keyCount,
            scoreValues.count == keyCount
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer top-k budget")
        }
        return try selectTopK(
            scoresBuffer: makeBuffer(scoreValues),
            keyCount: keyCount, topK: topK)
    }

    public func selectTopK(
        scoresBuffer: MTLBuffer, keyCount: Int, topK: Int
    ) throws -> [Int] {
        guard topK > 0, topK <= keyCount,
            scoresBuffer.length >= keyCount * MemoryLayout<Float>.size
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer top-k budget")
        }
        guard let keepBuffer = context.device.makeBuffer(
            length: keyCount, options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate indexer keep buffer")
        }
        do {
            try MetalOps.encodeQSAIndexerSelect(
                context: context, commandBuffer: command,
                scores: scoresBuffer, keep: keepBuffer,
                visibleKeys: keyCount, budget: topK, blockRatio: 1)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "indexer select command failed")
        }
        let pointer = keepBuffer.contents().bindMemory(
            to: UInt8.self, capacity: keyCount)
        var selected: [Int] = []
        selected.reserveCapacity(topK)
        for index in 0..<keyCount where pointer[index] != 0 {
            selected.append(index)
        }
        return selected
    }

    public func localCandidates(
        query: [Float], weights: [Float],
        keyCacheBF16: Data, keyCount: Int, topK: Int,
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize
    ) throws -> [Mistral5NanoIndexerCandidate] {
        guard rank >= 0, rank < worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP rank")
        }
        guard topK > 0, keyCount >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP candidate budget")
        }
        if keyCount == 0 { return [] }
        let scoreValues = try scores(
            query: query, weights: weights,
            keyCacheBF16: keyCacheBF16, keyCount: keyCount)
        return try candidates(
            scores: scoreValues, keyCount: keyCount, topK: topK,
            rank: rank, worldSize: worldSize)
    }

    public func localCandidates(
        query: [Float], weights: [Float],
        keyBuffer: MTLBuffer, keyCount: Int, topK: Int,
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize
    ) throws -> [Mistral5NanoIndexerCandidate] {
        guard rank >= 0, rank < worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP rank")
        }
        guard topK > 0, keyCount >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP candidate budget")
        }
        if keyCount == 0 { return [] }
        let budget = min(topK, keyCount)
        let combined = try scoreAndSelect(
            query: query, weights: weights,
            keyBuffer: keyBuffer, keyCount: keyCount, topK: budget)
        let pointer = combined.scores.contents().bindMemory(
            to: Float.self, capacity: keyCount)
        return combined.selected.map { localIndex in
            Mistral5NanoIndexerCandidate(
                score: pointer[localIndex],
                position: Mistral5NanoDCP.globalPosition(
                    localIndex: localIndex, rank: rank, worldSize: worldSize))
        }
    }

    public func encodeCandidates(
        query: MTLBuffer, weights: MTLBuffer, keyBuffer: MTLBuffer,
        keyCount: Int, topK: Int, command: MTLCommandBuffer
    ) throws -> (scores: MTLBuffer, keep: MTLBuffer) {
        guard keyCount > 0, topK > 0,
            query.length >= 512 * MemoryLayout<Float>.stride,
            weights.length >= 4 * MemoryLayout<Float>.stride,
            keyBuffer.length >= keyCount * 128 * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid encoded indexer candidate inputs")
        }
        let scoresBuffer = try scratchBuffer(
            "candidates.scores", length: keyCount * MemoryLayout<Float>.stride)
        let keepBuffer = try scratchBuffer(
            "candidates.keep", length: keyCount)
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate encoded candidate buffers")
        }
        let budget = min(topK, keyCount)
        var count = UInt32(keyCount)
        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(keyBuffer, offset: 0, index: 1)
        encoder.setBuffer(weights, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (keyCount + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        do {
            try MetalOps.encodeQSAIndexerSelect(
                context: context, commandBuffer: command,
                scores: scoresBuffer, keep: keepBuffer,
                visibleKeys: keyCount, budget: budget, blockRatio: 1)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
        return (scoresBuffer, keepBuffer)
    }

    /// Encodes a GPU q8 pack of one 128-element FP32 normalized key at `input` into
    /// `keyStorage.keysBuffer` / `scalesBuffer` row `row`.
    public func encodePackQ8(
        input: MTLBuffer, keyStorage: Mistral5NanoIndexerKeyStorage,
        row: Int, command: MTLCommandBuffer
    ) throws {
        guard keyStorage.precision == .q8, let scales = keyStorage.scalesBuffer,
            input.length >= 128 * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid q8 indexer key pack inputs")
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate q8 indexer pack encoder")
        }
        var rowsU: UInt32 = 1
        var strideU: UInt32 = 128
        var dstU = UInt32(row)
        encoder.setComputePipelineState(packPipelineQ8)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
        encoder.setBuffer(scales, offset: 0, index: 2)
        encoder.setBytes(&rowsU, length: 4, index: 3)
        encoder.setBytes(&strideU, length: 4, index: 4)
        encoder.setBytes(&dstU, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Synchronous q8 indexer scoring helper (tests / oracle comparison).
    public func scoresQ8(
        query: [Float], weights: [Float],
        keyStorage: Mistral5NanoIndexerKeyStorage, keyCount: Int
    ) throws -> [Float] {
        guard query.count == 512, weights.count == 4, keyCount > 0,
            keyStorage.precision == .q8,
            let scales = keyStorage.scalesBuffer,
            keyStorage.keysBuffer.length >= keyCount * 128
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid q8 indexer score inputs")
        }
        let queryBuffer = makeBuffer(query)
        let weightsBuffer = makeBuffer(weights)
        guard let scoresBuffer = context.device.makeBuffer(
            length: keyCount * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate q8 indexer score buffers")
        }
        var count = UInt32(keyCount)
        encoder.setComputePipelineState(scorePipelineQ8)
        encoder.setBuffer(queryBuffer, offset: 0, index: 0)
        encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
        encoder.setBuffer(weightsBuffer, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.setBuffer(scales, offset: 0, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (keyCount + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "q8 indexer score command failed")
        }
        let pointer = scoresBuffer.contents().bindMemory(to: Float.self, capacity: keyCount)
        return Array(UnsafeBufferPointer(start: pointer, count: keyCount))
    }

    public func encodeCandidatesQ8(
        query: MTLBuffer, weights: MTLBuffer,
        keyStorage: Mistral5NanoIndexerKeyStorage,
        keyCount: Int, topK: Int, command: MTLCommandBuffer
    ) throws -> (scores: MTLBuffer, keep: MTLBuffer) {
        guard keyCount > 0, topK > 0,
            keyStorage.precision == .q8,
            let scales = keyStorage.scalesBuffer,
            query.length >= 512 * MemoryLayout<Float>.stride,
            weights.length >= 4 * MemoryLayout<Float>.stride,
            keyStorage.keysBuffer.length >= keyCount * 128
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid q8 encoded indexer candidate inputs")
        }
        let scoresBuffer = try scratchBuffer(
            "candidates.scores", length: keyCount * MemoryLayout<Float>.stride)
        let keepBuffer = try scratchBuffer(
            "candidates.keep", length: keyCount)
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate q8 encoded candidate buffers")
        }
        let budget = min(topK, keyCount)
        var count = UInt32(keyCount)
        encoder.setComputePipelineState(scorePipelineQ8)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(keyStorage.keysBuffer, offset: 0, index: 1)
        encoder.setBuffer(weights, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.setBuffer(scales, offset: 0, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (keyCount + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        do {
            try MetalOps.encodeQSAIndexerSelect(
                context: context, commandBuffer: command,
                scores: scoresBuffer, keep: keepBuffer,
                visibleKeys: keyCount, budget: budget, blockRatio: 1)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
        return (scoresBuffer, keepBuffer)
    }

    public func readCandidates(
        scores: MTLBuffer, keep: MTLBuffer, keyCount: Int, topK: Int,
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize
    ) throws -> [Mistral5NanoIndexerCandidate] {
        guard keyCount > 0, topK > 0,
            scores.length >= keyCount * MemoryLayout<Float>.stride,
            keep.length >= keyCount
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid encoded candidate buffers")
        }
        let scorePointer = scores.contents().bindMemory(
            to: Float.self, capacity: keyCount)
        let keepPointer = keep.contents().bindMemory(
            to: UInt8.self, capacity: keyCount)
        let budget = min(topK, keyCount)
        var candidates: [Mistral5NanoIndexerCandidate] = []
        candidates.reserveCapacity(budget)
        for localIndex in 0..<keyCount where keepPointer[localIndex] != 0 {
            candidates.append(Mistral5NanoIndexerCandidate(
                score: scorePointer[localIndex],
                position: Mistral5NanoDCP.globalPosition(
                    localIndex: localIndex, rank: rank, worldSize: worldSize)))
            if candidates.count == budget { break }
        }
        return candidates
    }

    private func scoreAndSelect(
        query: [Float], weights: [Float],
        keyBuffer: MTLBuffer, keyCount: Int, topK: Int
    ) throws -> (scores: MTLBuffer, selected: [Int]) {
        guard query.count == 512, weights.count == 4, keyCount > 0,
            topK > 0, topK <= keyCount
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer score/select inputs")
        }
        guard keyBuffer.length >= keyCount * 128 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key buffer is smaller than keyCount")
        }
        let queryBuffer = makeBuffer(query)
        let weightsBuffer = makeBuffer(weights)
        guard let scoresBuffer = context.device.makeBuffer(
            length: keyCount * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let keepBuffer = context.device.makeBuffer(
                length: keyCount, options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate indexer score/select buffers")
        }
        var count = UInt32(keyCount)
        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(queryBuffer, offset: 0, index: 0)
        encoder.setBuffer(keyBuffer, offset: 0, index: 1)
        encoder.setBuffer(weightsBuffer, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (keyCount + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        do {
            try MetalOps.encodeQSAIndexerSelect(
                context: context, commandBuffer: command,
                scores: scoresBuffer, keep: keepBuffer,
                visibleKeys: keyCount, budget: topK, blockRatio: 1)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "indexer score/select failed")
        }
        let pointer = keepBuffer.contents().bindMemory(
            to: UInt8.self, capacity: keyCount)
        var selected: [Int] = []
        selected.reserveCapacity(topK)
        for index in 0..<keyCount where pointer[index] != 0 {
            selected.append(index)
        }
        return (scoresBuffer, selected)
    }

    private func candidates(
        scores scoreValues: [Float], keyCount: Int, topK: Int,
        rank: Int, worldSize: Int
    ) throws -> [Mistral5NanoIndexerCandidate] {
        let budget = min(topK, keyCount)
        let selected = try selectTopK(
            scores: scoreValues, keyCount: keyCount, topK: budget)
        return selected.map { localIndex in
            Mistral5NanoIndexerCandidate(
                score: scoreValues[localIndex],
                position: Mistral5NanoDCP.globalPosition(
                    localIndex: localIndex, rank: rank, worldSize: worldSize))
        }
    }

    private func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(
            to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private static let scoreShaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_value(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        kernel void indexer_scores(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const float* weights [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= count) return;
            float result = 0.0f;
            const uint keyBase = index * 128u;
            for (uint head = 0u; head < 4u; ++head) {
                float dot = 0.0f;
                const uint qBase = head * 128u;
                for (uint d = 0u; d < 128u; ++d) {
                    dot = fma(q[qBase + d], bf16_value(keys[keyBase + d]), dot);
                }
                result = fma(weights[head], dot, result);
            }
            scores[index] = result;
        }

        inline float q8_bf16_to_f32(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline ushort q8_f32_to_bf16(float value) {
            uint bits = as_type<uint>(value);
            uint lsb = (bits >> 16) & 1u;
            return ushort((bits + 0x7FFFu + lsb) >> 16);
        }

        inline float q8_round_bf16(float value) {
            return q8_bf16_to_f32(q8_f32_to_bf16(value));
        }

        kernel void indexer_scores_q8(
            device const float* q [[buffer(0)]],
            device const char* keys [[buffer(1)]],
            device const float* weights [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            device const float* scales [[buffer(5)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= count) return;
            const float scale = scales[index];
            const uint keyBase = index * 128u;
            float result = 0.0f;
            for (uint head = 0u; head < 4u; ++head) {
                float dot = 0.0f;
                const uint qBase = head * 128u;
                for (uint d = 0u; d < 128u; ++d) {
                    dot = fma(q[qBase + d], float(keys[keyBase + d]) * scale, dot);
                }
                result = fma(weights[head], dot, result);
            }
            scores[index] = result;
        }

        kernel void indexer_q8_pack_f32(
            device const float* x [[buffer(0)]],
            device char* dstKeys [[buffer(1)]],
            device float* dstScale [[buffer(2)]],
            constant uint& rows [[buffer(3)]],
            constant uint& inStride [[buffer(4)]],
            constant uint& dstBaseSlot [[buffer(5)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= rows) return;
            device const float* values = x + gid * inStride;
            float maxAbs = 0.0f;
            for (uint d = 0u; d < 128u; ++d) {
                const float v = q8_round_bf16(values[d]);
                const float a = abs(v);
                if (a > maxAbs) maxAbs = a;
            }
            const bool validScale = isfinite(maxAbs) && (maxAbs >= 1.17549435e-38f);
            const float scale = validScale ? (maxAbs / 127.0f) : 1.0f;
            const float inv = validScale ? (127.0f / maxAbs) : 0.0f;
            const uint dstSlot = dstBaseSlot + gid;
            device char* rowKeys = dstKeys + dstSlot * 128u;
            for (uint d = 0u; d < 128u; ++d) {
                const float v = q8_round_bf16(values[d]);
                float prod = (validScale && isfinite(v)) ? (v * inv) : 0.0f;
                float qf = isfinite(prod) ? rint(prod) : (prod > 0.0f ? 127.0f : (prod < 0.0f ? -127.0f : 0.0f));
                qf = clamp(qf, -127.0f, 127.0f);
                rowKeys[d] = char(int(qf));
            }
            dstScale[dstSlot] = scale;
        }
        """
}
