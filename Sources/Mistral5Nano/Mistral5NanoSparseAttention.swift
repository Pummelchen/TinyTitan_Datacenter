import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoSparseAttentionWeights: Sendable {
    public let wq: Data
    public let wk: Data
    public let wv: Data
    public let wo: Data

    public init(wq: Data, wk: Data, wv: Data, wo: Data) {
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
    }
}

public struct Mistral5NanoSparseProjection: Sendable {
    public let query: [Float]
    public let key: [Float]
    public let value: [Float]
}

public struct Mistral5NanoSparsePartial: Sendable {
    /// [4 * 256] normalized output over the local selected rows.
    public let attended: [Float]
    /// [4] log-sum-exp of the local selected scores.
    public let lse: [Float]
}

/// Sparse MQA attention over selected cached rows. `appendAndAttend` appends
/// the current BF16 K/V rows, attends the supplied selected positions, and
/// returns the local `o_proj` hidden partial.
public final class Mistral5NanoSparseWeightCache {
    fileprivate var batch2WeightCache: [String: MTLBuffer] = [:]
    fileprivate var batch4WeightCache: [String: MTLBuffer] = [:]
    fileprivate var batch8WeightCache: [String: MTLBuffer] = [:]
    public init() {}
}

public final class Mistral5NanoSparseAttention {
    private let context: MetalContext
    private let linear: Mistral5NanoBF16LinearKernel
    private let batch2GEMV: Mistral5NanoBatch2GEMV
    private let batch4GEMV: Mistral5NanoBatch4GEMV
    private let batch8GEMV: Mistral5NanoBatch8GEMV
    private let weightCache: Mistral5NanoSparseWeightCache
    private var batch8InputScratch: [MTLBuffer] = []
    private var batch8QueryScratch: [MTLBuffer] = []
    private var batch8KeyScratch: [MTLBuffer] = []
    private var batch8ValueScratch: [MTLBuffer] = []
    private var singleInputScratch: MTLBuffer?
    private var singleQueryScratch: MTLBuffer?
    private var singleKeyScratch: MTLBuffer?
    private var singleValueScratch: MTLBuffer?
    private var partialScratch: [String: MTLBuffer] = [:]
    private let scorePipeline: MTLComputePipelineState
    private let allScorePipeline: MTLComputePipelineState
    private let softmaxPipeline: MTLComputePipelineState
    private let outputPipeline: MTLComputePipelineState
    private let allOutputPipeline: MTLComputePipelineState
    private let storage: any Mistral5NanoKVCacheStorage

    public init(
        context: MetalContext? = nil,
        kvStorage: (any Mistral5NanoKVCacheStorage)? = nil,
        weightCache: Mistral5NanoSparseWeightCache? = nil
    ) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let library: MTLLibrary
        do {
            library = try resolved.device.makeLibrary(
                source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        self.context = resolved
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.batch2GEMV = try Mistral5NanoBatch2GEMV(context: resolved)
        self.batch4GEMV = try Mistral5NanoBatch4GEMV(context: resolved)
        self.batch8GEMV = try Mistral5NanoBatch8GEMV(context: resolved)
        self.weightCache = weightCache ?? Mistral5NanoSparseWeightCache()
        self.scorePipeline = try Self.makePipeline(
            resolved.device, library, "sparse_scores")
        self.allScorePipeline = try Self.makePipeline(
            resolved.device, library, "sparse_scores_all")
        self.softmaxPipeline = try Self.makePipeline(
            resolved.device, library, "sparse_softmax")
        self.outputPipeline = try Self.makePipeline(
            resolved.device, library, "sparse_output")
        self.allOutputPipeline = try Self.makePipeline(
            resolved.device, library, "sparse_output_all")
        self.storage = kvStorage ?? Mistral5NanoMemoryKVCacheStorage()
    }

    public var cachedTokenCount: Int {
        storage.count
    }

    public func reset() {
        storage.reset()
    }

    public func snapshotAllRows() throws -> (keys: Data, values: Data, rowCount: Int) {
        let snapshot = try storage.snapshotAllRows()
        return (snapshot.keys, snapshot.values, storage.count)
    }

    public func restoreAllRows(
        keys: Data, values: Data, rowCount: Int
    ) throws {
        guard let memory = storage as? Mistral5NanoMemoryKVCacheStorage else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "row snapshot restore requires memory KV storage")
        }
        try memory.restoreAllRows(keys: keys, values: values, rowCount: rowCount)
    }

    public func setRowsForAudit(_ rows: Int) throws {
        guard let file = storage as? Mistral5NanoFileKVCacheStorage else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "audit 1M decode requires file-backed sparse KV")
        }
        try file.setRowsForAudit(rows)
    }

    public func appendAndAttend(
        input: [Float], topKIndices: [Int],
        weights: Mistral5NanoSparseAttentionWeights
    ) throws -> [Float] {
        let projection = try project(input: input, weights: weights)
        try appendKeyValue(key: projection.key, value: projection.value)
        guard !topKIndices.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse attention selection is empty")
        }
        let partial = try partialAttention(
            query: projection.query, localIndices: topKIndices)
        return try applyOutputProjection(
            attended: partial.attended, weights: weights)
    }

    public func project(
        input: [Float], weights: Mistral5NanoSparseAttentionWeights
    ) throws -> Mistral5NanoSparseProjection {
        let command = try linear.makeCommandBuffer()
        let buffers = try encodeProject(
            input: input, weights: weights, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "sparse projection command failed")
        }
        return finalizeProjection(
            query: buffers.query, key: buffers.key, value: buffers.value)
    }

    private func ensureSingleProjectionScratch() throws {
        if singleInputScratch != nil { return }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard let input = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared),
            let query = context.device.makeBuffer(
                length: 1024 * 4, options: .storageModeShared),
            let key = context.device.makeBuffer(
                length: 256 * 4, options: .storageModeShared),
            let value = context.device.makeBuffer(
                length: 256 * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate persistent sparse single-token scratch")
        }
        singleInputScratch = input
        singleQueryScratch = query
        singleKeyScratch = key
        singleValueScratch = value
    }

    private func partialBuffer(_ key: String, length: Int) throws -> MTLBuffer {
        if let cached = partialScratch[key], cached.length >= length {
            return cached
        }
        guard let buffer = context.device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate persistent sparse attention scratch")
        }
        partialScratch[key] = buffer
        return buffer
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        _ = values.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, values.count * 4)
        }
    }

    private func upload(_ data: Data, into buffer: MTLBuffer) {
        _ = data.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, data.count)
        }
    }

    public func encodeProject(
        input: [Float], weights: Mistral5NanoSparseAttentionWeights,
        command: MTLCommandBuffer
    ) throws -> (query: MTLBuffer, key: MTLBuffer, value: MTLBuffer) {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard input.count == hidden else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse attention input must be 3072")
        }
        try ensureSingleProjectionScratch()
        let inputBuffer = singleInputScratch!
        let queryBuffer = singleQueryScratch!
        let keyBuffer = singleKeyScratch!
        let valueBuffer = singleValueScratch!
        upload(input, into: inputBuffer)
        try linear.encodeGEMV(
            weights: weights.wq, inputBuffer: inputBuffer,
            outputBuffer: queryBuffer, rows: 1024, columns: hidden,
            command: command)
        try linear.encodeGEMV(
            weights: weights.wk, inputBuffer: inputBuffer,
            outputBuffer: keyBuffer, rows: 256, columns: hidden,
            command: command)
        try linear.encodeGEMV(
            weights: weights.wv, inputBuffer: inputBuffer,
            outputBuffer: valueBuffer, rows: 256, columns: hidden,
            command: command)
        return (queryBuffer, keyBuffer, valueBuffer)
    }

    public func encodeProjectBatch2(
        inputA: [Float], inputB: [Float],
        weights: Mistral5NanoSparseAttentionWeights,
        command: MTLCommandBuffer
    ) throws -> (
        a: (query: MTLBuffer, key: MTLBuffer, value: MTLBuffer),
        b: (query: MTLBuffer, key: MTLBuffer, value: MTLBuffer)
    ) {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard inputA.count == hidden, inputB.count == hidden else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse batch-2 inputs must each have 3072 elements")
        }
        let inputABuffer = try batch2GEMV.makeFloatBuffer(inputA)
        let inputBBuffer = try batch2GEMV.makeFloatBuffer(inputB)
        func outputBuffer(_ count: Int) throws -> MTLBuffer {
            guard let buffer = context.device.makeBuffer(
                length: count * MemoryLayout<Float>.stride,
                options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate sparse batch-2 projection")
            }
            return buffer
        }
        let qA = try outputBuffer(1024), qB = try outputBuffer(1024)
        let kA = try outputBuffer(256), kB = try outputBuffer(256)
        let vA = try outputBuffer(256), vB = try outputBuffer(256)
        try batch2GEMV.encodeGEMV(
            weights: try batch2Weight("wq", data: weights.wq),
            inputA: inputABuffer, inputB: inputBBuffer,
            outputA: qA, outputB: qB,
            rows: 1024, columns: hidden, command: command)
        try batch2GEMV.encodeGEMV(
            weights: try batch2Weight("wk", data: weights.wk),
            inputA: inputABuffer, inputB: inputBBuffer,
            outputA: kA, outputB: kB,
            rows: 256, columns: hidden, command: command)
        try batch2GEMV.encodeGEMV(
            weights: try batch2Weight("wv", data: weights.wv),
            inputA: inputABuffer, inputB: inputBBuffer,
            outputA: vA, outputB: vB,
            rows: 256, columns: hidden, command: command)
        return ((qA, kA, vA), (qB, kB, vB))
    }

    public func encodeProjectBatch4(
        inputs: [[Float]],
        weights: Mistral5NanoSparseAttentionWeights,
        command: MTLCommandBuffer
    ) throws -> [(query: MTLBuffer, key: MTLBuffer, value: MTLBuffer)] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard inputs.count == 4, inputs.allSatisfy({ $0.count == hidden }) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse batch-4 inputs must each have 3072 elements")
        }
        let inputBuffers = try inputs.map { try batch4GEMV.makeFloatBuffer($0) }
        func outputBuffer(_ count: Int) throws -> MTLBuffer {
            guard let buffer = context.device.makeBuffer(
                length: count * MemoryLayout<Float>.stride,
                options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate sparse batch-4 projection")
            }
            return buffer
        }
        var queries: [MTLBuffer] = []
        var keys: [MTLBuffer] = []
        var values: [MTLBuffer] = []
        for _ in 0..<4 {
            queries.append(try outputBuffer(1024))
            keys.append(try outputBuffer(256))
            values.append(try outputBuffer(256))
        }
        try batch4GEMV.encodeGEMV(
            weights: try batch4Weight("wq", data: weights.wq),
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: queries[0], outputB: queries[1],
            outputC: queries[2], outputD: queries[3],
            rows: 1024, columns: hidden, command: command)
        try batch4GEMV.encodeGEMV(
            weights: try batch4Weight("wk", data: weights.wk),
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: keys[0], outputB: keys[1],
            outputC: keys[2], outputD: keys[3],
            rows: 256, columns: hidden, command: command)
        try batch4GEMV.encodeGEMV(
            weights: try batch4Weight("wv", data: weights.wv),
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: values[0], outputB: values[1],
            outputC: values[2], outputD: values[3],
            rows: 256, columns: hidden, command: command)
        return (0..<4).map {
            (queries[$0], keys[$0], values[$0])
        }
    }

    private func ensureBatch8Scratch() throws {
        if batch8InputScratch.count == 8 { return }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var inputs: [MTLBuffer] = []
        var queries: [MTLBuffer] = []
        var keys: [MTLBuffer] = []
        var values: [MTLBuffer] = []
        for _ in 0..<8 {
            guard let input = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared),
                let query = context.device.makeBuffer(
                    length: 1024 * 4, options: .storageModeShared),
                let key = context.device.makeBuffer(
                    length: 256 * 4, options: .storageModeShared),
                let value = context.device.makeBuffer(
                    length: 256 * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate persistent sparse batch-8 scratch")
            }
            inputs.append(input)
            queries.append(query)
            keys.append(key)
            values.append(value)
        }
        batch8InputScratch = inputs
        batch8QueryScratch = queries
        batch8KeyScratch = keys
        batch8ValueScratch = values
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        _ = values.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, values.count * 4)
        }
    }

    public func encodeProjectBatch8(
        inputs: [[Float]],
        weights: Mistral5NanoSparseAttentionWeights,
        command: MTLCommandBuffer
    ) throws -> [(query: MTLBuffer, key: MTLBuffer, value: MTLBuffer)] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard inputs.count == 8, inputs.allSatisfy({ $0.count == hidden }) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse batch-8 inputs must each have 3072 elements")
        }
        try ensureBatch8Scratch()
        let inputBuffers = batch8InputScratch
        let queries = batch8QueryScratch
        let keys = batch8KeyScratch
        let values = batch8ValueScratch
        for index in 0..<8 { upload(inputs[index], into: inputBuffers[index]) }
        try batch8GEMV.encodeGEMV(
            weights: try batch8Weight("wq", data: weights.wq),
            inputs: inputBuffers, outputs: queries,
            rows: 1024, columns: hidden, command: command)
        try batch8GEMV.encodeGEMV(
            weights: try batch8Weight("wk", data: weights.wk),
            inputs: inputBuffers, outputs: keys,
            rows: 256, columns: hidden, command: command)
        try batch8GEMV.encodeGEMV(
            weights: try batch8Weight("wv", data: weights.wv),
            inputs: inputBuffers, outputs: values,
            rows: 256, columns: hidden, command: command)
        return (0..<8).map { (queries[$0], keys[$0], values[$0]) }
    }

    private func batch8Weight(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache.batch8WeightCache[key] { return cached }
        let buffer = try batch8GEMV.makeWeightBuffer(data)
        weightCache.batch8WeightCache[key] = buffer
        return buffer
    }

    private func batch4Weight(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache.batch4WeightCache[key] { return cached }
        let buffer = try batch4GEMV.makeWeightBuffer(data)
        weightCache.batch4WeightCache[key] = buffer
        return buffer
    }

    private func batch2Weight(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache.batch2WeightCache[key] { return cached }
        let buffer = try batch2GEMV.makeWeightBuffer(data)
        weightCache.batch2WeightCache[key] = buffer
        return buffer
    }

    public func finalizeProjection(
        query: MTLBuffer, key: MTLBuffer, value: MTLBuffer
    ) -> Mistral5NanoSparseProjection {
        Mistral5NanoSparseProjection(
            query: roundToBF16(readFloats(query, count: 1024)),
            key: roundToBF16(readFloats(key, count: 256)),
            value: roundToBF16(readFloats(value, count: 256)))
    }

    public func appendKeyValue(
        key: [Float], value: [Float]
    ) throws {
        guard key.count == 256, value.count == 256 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV row must have 256 values")
        }
        let k = roundToBF16(key)
        let v = roundToBF16(value)
        try storage.append(
            keyBF16: bf16Data(k), valueBF16: bf16Data(v))
    }

    public func partialAttention(
        query: [Float], localIndices: [Int]
    ) throws -> Mistral5NanoSparsePartial {
        try partialAttention(
            query: query, localIndices: localIndices, headCount: 4)
    }

    public func partialAttention(
        query: [Float], localIndices: [Int], headCount: Int
    ) throws -> Mistral5NanoSparsePartial {
        guard headCount > 0, query.count == headCount * 256 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse query must have headCount * 256 values")
        }
        if localIndices.isEmpty {
            return Mistral5NanoSparsePartial(
                attended: [Float](repeating: 0, count: headCount * 256),
                lse: [Float](repeating: -Float.infinity, count: headCount))
        }
        let count = localIndices.count
        guard count <= 2048 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse attention selection exceeds 2048")
        }
        let rows = try storage.readRows(localIndices)
        guard rows.keys.count == count * 256 * 2,
            rows.values.count == count * 256 * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV row read size mismatch")
        }
        let qBuffer = try partialBuffer("q", length: query.count * 4)
        let keyBuffer = try partialBuffer("k", length: rows.keys.count)
        let valueBuffer = try partialBuffer("v", length: rows.values.count)
        let indicesBuffer = try partialBuffer("indices", length: count * 4)
        let scoresBuffer = try partialBuffer(
            "scores", length: headCount * count * 4)
        let lseBuffer = try partialBuffer("lse", length: headCount * 4)
        let outputBuffer = try partialBuffer(
            "output", length: headCount * 256 * 4)
        upload(query, into: qBuffer)
        upload(rows.keys, into: keyBuffer)
        upload(rows.values, into: valueBuffer)
        let indexValues = (0..<count).map { Int32($0) }
        _ = indexValues.withUnsafeBytes { raw in
            memcpy(indicesBuffer.contents(), raw.baseAddress!, count * 4)
        }
        guard let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate sparse attention buffers")
        }
        var countValue = UInt32(count)
        var headCountValue = UInt32(headCount)
        var scale = Float(1.0 / 256.0).squareRoot()
        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(qBuffer, offset: 0, index: 0)
        encoder.setBuffer(keyBuffer, offset: 0, index: 1)
        encoder.setBuffer(indicesBuffer, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&countValue, length: 4, index: 4)
        encoder.setBytes(&scale, length: 4, index: 5)
        encoder.setBytes(&headCountValue, length: 4, index: 6)
        encoder.dispatchThreads(
            MTLSize(width: headCount * count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encoder.setComputePipelineState(softmaxPipeline)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
        encoder.setBytes(&countValue, length: 4, index: 1)
        encoder.setBuffer(lseBuffer, offset: 0, index: 2)
        encoder.setBytes(&headCountValue, length: 4, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: headCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headCount, height: 1, depth: 1))

        encoder.setComputePipelineState(outputPipeline)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
        encoder.setBuffer(valueBuffer, offset: 0, index: 1)
        encoder.setBuffer(indicesBuffer, offset: 0, index: 2)
        encoder.setBuffer(outputBuffer, offset: 0, index: 3)
        encoder.setBytes(&countValue, length: 4, index: 4)
        encoder.setBytes(&headCountValue, length: 4, index: 5)
        encoder.dispatchThreads(
            MTLSize(width: 256, height: headCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "sparse attention command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: headCount * 256)
        let lsePointer = lseBuffer.contents().bindMemory(
            to: Float.self, capacity: headCount)
        return Mistral5NanoSparsePartial(
            attended: Array(UnsafeBufferPointer(
                start: pointer, count: headCount * 256)),
            lse: Array(UnsafeBufferPointer(start: lsePointer, count: headCount)))
    }

    public func partialAttentionAll(
        query: [Float], headCount: Int
    ) throws -> Mistral5NanoSparsePartial {
        guard headCount > 0, query.count == headCount * 256 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "all-visible sparse query must have headCount * 256 values")
        }
        let count = storage.count
        guard count > 0, count <= 2048 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "all-visible sparse attention row count is invalid")
        }
        let rows = try storage.snapshotAllRows()
        guard rows.keys.count == count * 256 * 2,
            rows.values.count == count * 256 * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "all-visible sparse KV snapshot size mismatch")
        }
        let qBuffer = try partialBuffer("q", length: query.count * 4)
        let keyBuffer = try partialBuffer("k", length: rows.keys.count)
        let valueBuffer = try partialBuffer("v", length: rows.values.count)
        let scoresBuffer = try partialBuffer(
            "scores", length: headCount * count * 4)
        let lseBuffer = try partialBuffer("lse", length: headCount * 4)
        let outputBuffer = try partialBuffer(
            "output", length: headCount * 256 * 4)
        upload(query, into: qBuffer)
        upload(rows.keys, into: keyBuffer)
        upload(rows.values, into: valueBuffer)
        guard let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate all-visible sparse attention buffers")
        }
        var countValue = UInt32(count)
        var headCountValue = UInt32(headCount)
        var scale = Float(1.0 / 256.0).squareRoot()
        encoder.setComputePipelineState(allScorePipeline)
        encoder.setBuffer(qBuffer, offset: 0, index: 0)
        encoder.setBuffer(keyBuffer, offset: 0, index: 1)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 2)
        encoder.setBytes(&countValue, length: 4, index: 3)
        encoder.setBytes(&scale, length: 4, index: 4)
        encoder.setBytes(&headCountValue, length: 4, index: 5)
        encoder.dispatchThreads(
            MTLSize(width: headCount * count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.setComputePipelineState(softmaxPipeline)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
        encoder.setBytes(&countValue, length: 4, index: 1)
        encoder.setBuffer(lseBuffer, offset: 0, index: 2)
        encoder.setBytes(&headCountValue, length: 4, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: headCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headCount, height: 1, depth: 1))
        encoder.setComputePipelineState(allOutputPipeline)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
        encoder.setBuffer(valueBuffer, offset: 0, index: 1)
        encoder.setBuffer(outputBuffer, offset: 0, index: 2)
        encoder.setBytes(&countValue, length: 4, index: 3)
        encoder.setBytes(&headCountValue, length: 4, index: 4)
        encoder.dispatchThreads(
            MTLSize(width: 256, height: headCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription
                    ?? "all-visible sparse attention command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: headCount * 256)
        let lsePointer = lseBuffer.contents().bindMemory(
            to: Float.self, capacity: headCount)
        return Mistral5NanoSparsePartial(
            attended: Array(UnsafeBufferPointer(
                start: pointer, count: headCount * 256)),
            lse: Array(UnsafeBufferPointer(start: lsePointer, count: headCount)))
    }

    public func applyOutputProjection(
        attended: [Float], weights: Mistral5NanoSparseAttentionWeights
    ) throws -> [Float] {
        guard attended.count == 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse attention output must have 1024 values")
        }
        let rounded = roundToBF16(attended)
        return try linear.gemv(
            weights: weights.wo, input: rounded,
            rows: Mistral5NanoModelGeometry.hiddenSize, columns: 1024)
    }

    private static func makePipeline(
        _ device: MTLDevice, _ library: MTLLibrary, _ name: String
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw Mistral5NanoMetalError.missingFunction(name)
        }
        return try device.makeComputePipelineState(function: function)
    }

    private func roundToBF16(_ values: [Float]) -> [Float] {
        values.map { BF16.toFloat(BF16.fromFloat($0)) }
    }

    private func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(
            to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func bf16Data(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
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

    private func makeBuffer(_ values: [Int32]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_value(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        kernel void sparse_scores(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const int* indices [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            constant float& scale [[buffer(5)]],
            constant uint& heads [[buffer(6)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= heads * count) return;
            const uint head = gid / count;
            const uint pos = gid % count;
            const int keyIndex = indices[pos];
            if (keyIndex < 0) {
                scores[gid] = -INFINITY;
                return;
            }
            const uint qBase = head * 256u;
            const uint kBase = uint(keyIndex) * 256u;
            float dot = 0.0f;
            for (uint d = 0u; d < 256u; ++d) {
                dot = fma(q[qBase + d], bf16_value(keys[kBase + d]), dot);
            }
            scores[gid] = dot * scale;
        }

        kernel void sparse_scores_all(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant float& scale [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= heads * count) return;
            const uint head = gid / count;
            const uint pos = gid % count;
            const uint qBase = head * 256u;
            const uint kBase = pos * 256u;
            float dot = 0.0f;
            for (uint d = 0u; d < 256u; ++d) {
                dot = fma(q[qBase + d], bf16_value(keys[kBase + d]), dot);
            }
            scores[gid] = dot * scale;
        }

        kernel void sparse_output_all(
            device const float* weights [[buffer(0)]],
            device const ushort* values [[buffer(1)]],
            device float* output [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            constant uint& heads [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint head = gid.y;
            const uint d = gid.x;
            if (head >= heads || d >= 256u) return;
            float acc = 0.0f;
            for (uint pos = 0u; pos < count; ++pos) {
                acc = fma(
                    weights[head * count + pos],
                    bf16_value(values[pos * 256u + d]), acc);
            }
            output[head * 256u + d] = acc;
        }

        kernel void sparse_softmax(
            device float* scores [[buffer(0)]],
            constant uint& count [[buffer(1)]],
            device float* lse [[buffer(2)]],
            constant uint& heads [[buffer(3)]],
            uint head [[thread_position_in_grid]])
        {
            if (head >= heads) return;
            const uint base = head * count;
            float maximum = -INFINITY;
            for (uint pos = 0u; pos < count; ++pos) {
                maximum = max(maximum, scores[base + pos]);
            }
            float sum = 0.0f;
            for (uint pos = 0u; pos < count; ++pos) {
                float value = exp(scores[base + pos] - maximum);
                scores[base + pos] = value;
                sum += value;
            }
            lse[head] = maximum + log(sum);
            for (uint pos = 0u; pos < count; ++pos) {
                scores[base + pos] /= sum;
            }
        }

        kernel void sparse_output(
            device const float* weights [[buffer(0)]],
            device const ushort* values [[buffer(1)]],
            device const int* indices [[buffer(2)]],
            device float* output [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint head = gid.y;
            const uint d = gid.x;
            if (head >= heads || d >= 256u) return;
            float acc = 0.0f;
            for (uint pos = 0u; pos < count; ++pos) {
                int index = indices[pos];
                if (index < 0) continue;
                acc = fma(
                    weights[head * count + pos],
                    bf16_value(values[uint(index) * 256u + d]), acc);
            }
            output[head * 256u + d] = acc;
        }
        """
}
