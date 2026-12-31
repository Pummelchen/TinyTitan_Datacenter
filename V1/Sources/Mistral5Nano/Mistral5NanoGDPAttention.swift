import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoGDPAttentionWeights: Sendable {
    public let projection: Data
    public let wq: Data
    public let wk: Data
    public let wv: Data
    public let wo: Data
    public let woGate: Data
    public let qConv: Data
    public let kConv: Data
    public let vConv: Data
    public let wBeta: Data
    public let wDecay: Data
    public let aLog: Data
    public let dtBias: Data
    public let oNorm: Data

    public init(
        wq: Data, wk: Data, wv: Data, wo: Data, woGate: Data,
        qConv: Data, kConv: Data, vConv: Data,
        wBeta: Data, wDecay: Data, aLog: Data, dtBias: Data,
        oNorm: Data
    ) {
        var combined = Data()
        combined.reserveCapacity(
            wq.count + wk.count + wv.count + woGate.count
                + wDecay.count + wBeta.count)
        combined.append(wq)
        combined.append(wk)
        combined.append(wv)
        combined.append(woGate)
        combined.append(wDecay)
        combined.append(wBeta)
        let qEnd = wq.count
        let kEnd = qEnd + wk.count
        let vEnd = kEnd + wv.count
        let gateEnd = vEnd + woGate.count
        let decayEnd = gateEnd + wDecay.count
        self.projection = combined
        self.wq = combined[..<qEnd]
        self.wk = combined[qEnd..<kEnd]
        self.wv = combined[kEnd..<vEnd]
        self.woGate = combined[vEnd..<gateEnd]
        self.wDecay = combined[gateEnd..<decayEnd]
        self.wBeta = combined[decayEnd...]
        self.wo = wo
        self.qConv = qConv
        self.kConv = kConv
        self.vConv = vConv
        self.aLog = aLog
        self.dtBias = dtBias
        self.oNorm = oNorm
    }
}

public struct Mistral5NanoGDPStateSnapshot: Sendable {
    public let qConv: Data
    public let kConv: Data
    public let vConv: Data
    public let recurrent: Data
}

/// One-rank GDP attention decode. The returned hidden vector is the local
/// `o_proj` partial and must be summed across the four ranks.
public final class Mistral5NanoGDPWeightCache {
    fileprivate var batch2Weights: [String: MTLBuffer] = [:]
    fileprivate var batch4Weights: [String: MTLBuffer] = [:]
    fileprivate var batch8Weights: [String: MTLBuffer] = [:]
    public init() {}
}

public final class Mistral5NanoGDPAttention {
    private let context: MetalContext
    private let linear: Mistral5NanoBF16LinearKernel
    private let gdp: Mistral5NanoGDPKernel
    private let batch2GEMV: Mistral5NanoBatch2GEMV
    private let batch4GEMV: Mistral5NanoBatch4GEMV
    private let batch8GEMV: Mistral5NanoBatch8GEMV
    private let weightCache: Mistral5NanoGDPWeightCache
    private var batch8InputScratch: [MTLBuffer] = []
    private var batch8FusedScratch: [MTLBuffer] = []
    private var batch8NormedScratch: [MTLBuffer] = []
    private var batch8OutputScratch: [MTLBuffer] = []
    private let qConvState: MTLBuffer
    private let kConvState: MTLBuffer
    private let vConvState: MTLBuffer
    private let recurrentState: MTLBuffer
    private var scratch: [String: MTLBuffer] = [:]

    public init(
        context: MetalContext? = nil,
        weightCache: Mistral5NanoGDPWeightCache? = nil
    ) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.context = resolved
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.gdp = try Mistral5NanoGDPKernel(context: resolved)
        self.batch2GEMV = try Mistral5NanoBatch2GEMV(context: resolved)
        self.batch4GEMV = try Mistral5NanoBatch4GEMV(context: resolved)
        self.batch8GEMV = try Mistral5NanoBatch8GEMV(context: resolved)
        self.weightCache = weightCache ?? Mistral5NanoGDPWeightCache()
        let qChannels = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks * Mistral5NanoModelGeometry.gdpQKHeadDim
        let kChannels = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks * Mistral5NanoModelGeometry.gdpQKHeadDim
            * Mistral5NanoModelGeometry.gdpHouseholderCount
        let vChannels = Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks * Mistral5NanoModelGeometry.gdpVHeadDim
            * Mistral5NanoModelGeometry.gdpHouseholderCount
        guard let qConvState = resolved.device.makeBuffer(
            length: qChannels * 3 * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let kConvState = resolved.device.makeBuffer(
                length: kChannels * 3 * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let vConvState = resolved.device.makeBuffer(
                length: vChannels * 3 * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let recurrentState = resolved.device.makeBuffer(
                length: 6 * Mistral5NanoModelGeometry.gdpQKHeadDim
                    * Mistral5NanoModelGeometry.gdpVHeadDim
                    * MemoryLayout<Float>.stride,
                options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate GDP state")
        }
        self.qConvState = qConvState
        self.kConvState = kConvState
        self.vConvState = vConvState
        self.recurrentState = recurrentState
        resetState()
    }

    public func snapshotState() -> Mistral5NanoGDPStateSnapshot {
        Mistral5NanoGDPStateSnapshot(
            qConv: Data(bytes: qConvState.contents(), count: qConvState.length),
            kConv: Data(bytes: kConvState.contents(), count: kConvState.length),
            vConv: Data(bytes: vConvState.contents(), count: vConvState.length),
            recurrent: Data(bytes: recurrentState.contents(), count: recurrentState.length))
    }

    public func restoreState(_ snapshot: Mistral5NanoGDPStateSnapshot) throws {
        guard snapshot.qConv.count == qConvState.length,
            snapshot.kConv.count == kConvState.length,
            snapshot.vConv.count == vConvState.length,
            snapshot.recurrent.count == recurrentState.length
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "GDP state snapshot size mismatch")
        }
        _ = snapshot.qConv.withUnsafeBytes { memcpy(qConvState.contents(), $0.baseAddress!, snapshot.qConv.count) }
        _ = snapshot.kConv.withUnsafeBytes { memcpy(kConvState.contents(), $0.baseAddress!, snapshot.kConv.count) }
        _ = snapshot.vConv.withUnsafeBytes { memcpy(vConvState.contents(), $0.baseAddress!, snapshot.vConv.count) }
        _ = snapshot.recurrent.withUnsafeBytes { memcpy(recurrentState.contents(), $0.baseAddress!, snapshot.recurrent.count) }
    }

    public func resetState() {
        memset(qConvState.contents(), 0, qConvState.length)
        memset(kConvState.contents(), 0, kConvState.length)
        memset(vConvState.contents(), 0, vConvState.length)
        memset(recurrentState.contents(), 0, recurrentState.length)
    }

    public func decode(
        input: [Float], weights: Mistral5NanoGDPAttentionWeights
    ) throws -> [Float] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard input.count == hidden else {
            throw Mistral5NanoMetalError.invalidBuffer("GDP input must have 3072 elements")
        }
        let localKeyHeads = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks
        let localValueHeads = Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks
        let keyDim = Mistral5NanoModelGeometry.gdpQKHeadDim
        let valueDim = Mistral5NanoModelGeometry.gdpVHeadDim
        let householders = Mistral5NanoModelGeometry.gdpHouseholderCount
        let qDim = localKeyHeads * keyDim
        let kDim = localKeyHeads * householders * keyDim
        let vDim = localValueHeads * householders * valueDim
        let outDim = localValueHeads * valueDim

        let command = try linear.makeCommandBuffer()
        let totalRows = qDim + kDim + vDim + outDim
            + localValueHeads + localValueHeads * householders
        let fused = try linear.encodeProjectionFused(
            weights: weights.projection, input: input,
            rows: totalRows, command: command)
        let kRow = qDim
        let vRow = kRow + kDim
        let gateRow = vRow + vDim
        let decayRow = gateRow + outDim
        let betaRow = decayRow + localValueHeads
        let convolutions = try convolveBatch(
            input: fused, offsets: [0, kRow, vRow],
            states: [qConvState, kConvState, vConvState],
            weights: [weights.qConv, weights.kConv, weights.vConv],
            channels: [qDim, kDim, vDim], command: command)
        let deltaBuffer = try gdp.encodePrepareAndDelta(
            qConv: convolutions[0], kConv: convolutions[1],
            vConv: convolutions[2], decayLogits: fused, betaLogits: fused,
            aLogBF16: weights.aLog, dtBiasBF16: weights.dtBias,
            state: recurrentState, command: command,
            decayOffset: decayRow * 4, betaOffset: betaRow * 4)
        let normedBuffer = try gdp.encodeGatedNorm(
            yBuffer: deltaBuffer, gateBuffer: fused,
            weightBF16: weights.oNorm,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            command: command, gateOffset: gateRow * 4)
        let outputBuffer = try scratchBuffer(
            "gdp.output", length: hidden * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.wo, inputBuffer: normedBuffer,
            outputBuffer: outputBuffer, rows: hidden, columns: outDim,
            command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "GDP output command failed")
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: hidden)
        return Array(UnsafeBufferPointer(start: pointer, count: hidden))
    }

    /// Shared-sequence batch-2 GDP decode. The projection and output GEMVs
    /// reuse weights across the two positions; the convolution and recurrent
    /// state updates remain strictly sequential.
    public func decodeBatch2(
        inputA: [Float], inputB: [Float],
        weights: Mistral5NanoGDPAttentionWeights
    ) throws -> (a: [Float], b: [Float]) {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard inputA.count == hidden, inputB.count == hidden else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-2 GDP inputs must each have 3072 elements")
        }
        let localKeyHeads = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks
        let localValueHeads = Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks
        let keyDim = Mistral5NanoModelGeometry.gdpQKHeadDim
        let valueDim = Mistral5NanoModelGeometry.gdpVHeadDim
        let householders = Mistral5NanoModelGeometry.gdpHouseholderCount
        let qDim = localKeyHeads * keyDim
        let kDim = localKeyHeads * householders * keyDim
        let vDim = localValueHeads * householders * valueDim
        let outDim = localValueHeads * valueDim
        let totalRows = qDim + kDim + vDim + outDim
            + localValueHeads + localValueHeads * householders
        let kRow = qDim
        let vRow = kRow + kDim
        let gateRow = vRow + vDim
        let decayRow = gateRow + outDim
        let betaRow = decayRow + localValueHeads
        let command = try linear.makeCommandBuffer()
        let inputABuffer = try batch2GEMV.makeFloatBuffer(inputA)
        let inputBBuffer = try batch2GEMV.makeFloatBuffer(inputB)
        let fusedA = try scratchBuffer(
            "gdp.batch2.fusedA", length: totalRows * 4)
        let fusedB = try scratchBuffer(
            "gdp.batch2.fusedB", length: totalRows * 4)
        let projectionWeights = try batch2Weight(
            "projection", data: weights.projection)
        try batch2GEMV.encodeGEMV(
            weights: projectionWeights,
            inputA: inputABuffer, inputB: inputBBuffer,
            outputA: fusedA, outputB: fusedB,
            rows: totalRows, columns: hidden, command: command)
        let convolutionsA = try convolveBatch(
            input: fusedA, offsets: [0, kRow, vRow],
            states: [qConvState, kConvState, vConvState],
            weights: [weights.qConv, weights.kConv, weights.vConv],
            channels: [qDim, kDim, vDim], command: command)
        let deltaA = try gdp.encodePrepareAndDelta(
            qConv: convolutionsA[0], kConv: convolutionsA[1],
            vConv: convolutionsA[2], decayLogits: fusedA, betaLogits: fusedA,
            aLogBF16: weights.aLog, dtBiasBF16: weights.dtBias,
            state: recurrentState, command: command,
            decayOffset: decayRow * 4, betaOffset: betaRow * 4)
        let normedAOutput = try scratchBuffer(
            "gdp.batch2.normedA", length: outDim * 4)
        let normedA = try gdp.encodeGatedNorm(
            yBuffer: deltaA, gateBuffer: fusedA,
            weightBF16: weights.oNorm,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            command: command, gateOffset: gateRow * 4,
            outputBuffer: normedAOutput)
        let convolutionsB = try convolveBatch(
            input: fusedB, offsets: [0, kRow, vRow],
            states: [qConvState, kConvState, vConvState],
            weights: [weights.qConv, weights.kConv, weights.vConv],
            channels: [qDim, kDim, vDim], command: command)
        let deltaB = try gdp.encodePrepareAndDelta(
            qConv: convolutionsB[0], kConv: convolutionsB[1],
            vConv: convolutionsB[2], decayLogits: fusedB, betaLogits: fusedB,
            aLogBF16: weights.aLog, dtBiasBF16: weights.dtBias,
            state: recurrentState, command: command,
            decayOffset: decayRow * 4, betaOffset: betaRow * 4)
        let normedBOutput = try scratchBuffer(
            "gdp.batch2.normedB", length: outDim * 4)
        let normedB = try gdp.encodeGatedNorm(
            yBuffer: deltaB, gateBuffer: fusedB,
            weightBF16: weights.oNorm,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            command: command, gateOffset: gateRow * 4,
            outputBuffer: normedBOutput)
        let outputABuffer = try scratchBuffer(
            "gdp.batch2.outA", length: hidden * 4)
        let outputBBuffer = try scratchBuffer(
            "gdp.batch2.outB", length: hidden * 4)
        let woWeights = try batch2Weight("wo", data: weights.wo)
        try batch2GEMV.encodeGEMV(
            weights: woWeights, inputA: normedA, inputB: normedB,
            outputA: outputABuffer, outputB: outputBBuffer,
            rows: hidden, columns: outDim, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "batch-2 GDP decode command failed")
        let pointerA = outputABuffer.contents().bindMemory(to: Float.self, capacity: hidden)
        let pointerB = outputBBuffer.contents().bindMemory(to: Float.self, capacity: hidden)
        return (
            Array(UnsafeBufferPointer(start: pointerA, count: hidden)),
            Array(UnsafeBufferPointer(start: pointerB, count: hidden))
        )
    }

    /// Shared-sequence batch-4 GDP decode. Projection and output GEMVs reuse
    /// weights across four positions; convolution and recurrent state updates
    /// remain strictly sequential in token order.
    public func decodeBatch4(
        inputs: [[Float]],
        weights: Mistral5NanoGDPAttentionWeights
    ) throws -> [[Float]] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard inputs.count == 4, inputs.allSatisfy({ $0.count == hidden }) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-4 GDP inputs must each have 3072 elements")
        }
        let localKeyHeads = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks
        let localValueHeads = Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks
        let keyDim = Mistral5NanoModelGeometry.gdpQKHeadDim
        let valueDim = Mistral5NanoModelGeometry.gdpVHeadDim
        let householders = Mistral5NanoModelGeometry.gdpHouseholderCount
        let qDim = localKeyHeads * keyDim
        let kDim = localKeyHeads * householders * keyDim
        let vDim = localValueHeads * householders * valueDim
        let outDim = localValueHeads * valueDim
        let totalRows = qDim + kDim + vDim + outDim
            + localValueHeads + localValueHeads * householders
        let kRow = qDim
        let vRow = kRow + kDim
        let gateRow = vRow + vDim
        let decayRow = gateRow + outDim
        let betaRow = decayRow + localValueHeads
        let command = try linear.makeCommandBuffer()
        let inputBuffers = try inputs.map { try batch4GEMV.makeFloatBuffer($0) }
        guard let fusedA = context.device.makeBuffer(
                length: totalRows * 4, options: .storageModeShared),
            let fusedB = context.device.makeBuffer(
                length: totalRows * 4, options: .storageModeShared),
            let fusedC = context.device.makeBuffer(
                length: totalRows * 4, options: .storageModeShared),
            let fusedD = context.device.makeBuffer(
                length: totalRows * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-4 GDP fused buffers")
        }
        let fusedBuffers = [fusedA, fusedB, fusedC, fusedD]
        let projectionWeights = try batch4Weight(
            "projection", data: weights.projection)
        try batch4GEMV.encodeGEMV(
            weights: projectionWeights,
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: fusedA, outputB: fusedB,
            outputC: fusedC, outputD: fusedD,
            rows: totalRows, columns: hidden, command: command)
        var normedBuffers: [MTLBuffer] = []
        for token in 0..<4 {
            let fused = fusedBuffers[token]
            let convolutions = try convolveBatch(
                input: fused, offsets: [0, kRow, vRow],
                states: [qConvState, kConvState, vConvState],
                weights: [weights.qConv, weights.kConv, weights.vConv],
                channels: [qDim, kDim, vDim], command: command)
            let delta = try gdp.encodePrepareAndDelta(
                qConv: convolutions[0], kConv: convolutions[1],
                vConv: convolutions[2], decayLogits: fused,
                betaLogits: fused,
                aLogBF16: weights.aLog, dtBiasBF16: weights.dtBias,
                state: recurrentState, command: command,
                decayOffset: decayRow * 4, betaOffset: betaRow * 4)
            guard let normed = context.device.makeBuffer(
                    length: outDim * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate batch-4 GDP norm buffer")
            }
            _ = try gdp.encodeGatedNorm(
                yBuffer: delta, gateBuffer: fused,
                weightBF16: weights.oNorm,
                eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
                command: command, gateOffset: gateRow * 4,
                outputBuffer: normed)
            normedBuffers.append(normed)
        }
        guard let outputA = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared),
            let outputB = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared),
            let outputC = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared),
            let outputD = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-4 GDP outputs")
        }
        let woWeights = try batch4Weight("wo", data: weights.wo)
        try batch4GEMV.encodeGEMV(
            weights: woWeights,
            inputA: normedBuffers[0], inputB: normedBuffers[1],
            inputC: normedBuffers[2], inputD: normedBuffers[3],
            outputA: outputA, outputB: outputB,
            outputC: outputC, outputD: outputD,
            rows: hidden, columns: outDim, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "batch-4 GDP decode command failed")
        return [outputA, outputB, outputC, outputD].map { buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: hidden)
            return Array(UnsafeBufferPointer(start: pointer, count: hidden))
        }
    }

    private func ensureBatch8Scratch(totalRows: Int, outDim: Int) throws {
        if batch8InputScratch.count == 8 { return }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var inputs: [MTLBuffer] = []
        var fused: [MTLBuffer] = []
        var normed: [MTLBuffer] = []
        var outputs: [MTLBuffer] = []
        for _ in 0..<8 {
            guard let input = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared),
                let fusedBuffer = context.device.makeBuffer(
                    length: totalRows * 4, options: .storageModeShared),
                let normedBuffer = context.device.makeBuffer(
                    length: outDim * 4, options: .storageModeShared),
                let output = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate persistent GDP batch-8 scratch")
            }
            inputs.append(input)
            fused.append(fusedBuffer)
            normed.append(normedBuffer)
            outputs.append(output)
        }
        batch8InputScratch = inputs
        batch8FusedScratch = fused
        batch8NormedScratch = normed
        batch8OutputScratch = outputs
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        _ = values.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, values.count * 4)
        }
    }

    public func decodeBatch8(
        inputs: [[Float]],
        weights: Mistral5NanoGDPAttentionWeights
    ) throws -> [[Float]] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard inputs.count == 8, inputs.allSatisfy({ $0.count == hidden }) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-8 GDP inputs must each have 3072 elements")
        }
        let localKeyHeads = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks
        let localValueHeads = Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks
        let keyDim = Mistral5NanoModelGeometry.gdpQKHeadDim
        let valueDim = Mistral5NanoModelGeometry.gdpVHeadDim
        let householders = Mistral5NanoModelGeometry.gdpHouseholderCount
        let qDim = localKeyHeads * keyDim
        let kDim = localKeyHeads * householders * keyDim
        let vDim = localValueHeads * householders * valueDim
        let outDim = localValueHeads * valueDim
        let totalRows = qDim + kDim + vDim + outDim
            + localValueHeads + localValueHeads * householders
        let kRow = qDim
        let vRow = kRow + kDim
        let gateRow = vRow + vDim
        let decayRow = gateRow + outDim
        let betaRow = decayRow + localValueHeads
        let command = try linear.makeCommandBuffer()
        try ensureBatch8Scratch(totalRows: totalRows, outDim: outDim)
        let inputBuffers = batch8InputScratch
        let fusedBuffers = batch8FusedScratch
        for index in 0..<8 { upload(inputs[index], into: inputBuffers[index]) }
        let projectionWeights = try batch8Weight(
            "projection", data: weights.projection)
        try batch8GEMV.encodeGEMV(
            weights: projectionWeights, inputs: inputBuffers,
            outputs: fusedBuffers, rows: totalRows, columns: hidden,
            command: command)
        let normedBuffers = batch8NormedScratch
        for token in 0..<8 {
            let fused = fusedBuffers[token]
            let convolutions = try convolveBatch(
                input: fused, offsets: [0, kRow, vRow],
                states: [qConvState, kConvState, vConvState],
                weights: [weights.qConv, weights.kConv, weights.vConv],
                channels: [qDim, kDim, vDim], command: command)
            let delta = try gdp.encodePrepareAndDelta(
                qConv: convolutions[0], kConv: convolutions[1],
                vConv: convolutions[2], decayLogits: fused,
                betaLogits: fused,
                aLogBF16: weights.aLog, dtBiasBF16: weights.dtBias,
                state: recurrentState, command: command,
                decayOffset: decayRow * 4, betaOffset: betaRow * 4)
            _ = try gdp.encodeGatedNorm(
                yBuffer: delta, gateBuffer: fused,
                weightBF16: weights.oNorm,
                eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
                command: command, gateOffset: gateRow * 4,
                outputBuffer: normedBuffers[token])
        }
        let outputBuffers = batch8OutputScratch
        let woWeights = try batch8Weight("wo", data: weights.wo)
        try batch8GEMV.encodeGEMV(
            weights: woWeights, inputs: normedBuffers, outputs: outputBuffers,
            rows: hidden, columns: outDim, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "batch-8 GDP decode command failed")
        return outputBuffers.map { buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: hidden)
            return Array(UnsafeBufferPointer(start: pointer, count: hidden))
        }
    }

    private func batch8Weight(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache.batch8Weights[key] { return cached }
        let buffer = try batch8GEMV.makeWeightBuffer(data)
        weightCache.batch8Weights[key] = buffer
        return buffer
    }

    private func batch4Weight(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache.batch4Weights[key] { return cached }
        let buffer = try batch4GEMV.makeWeightBuffer(data)
        weightCache.batch4Weights[key] = buffer
        return buffer
    }

    private func batch2Weight(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache.batch2Weights[key] { return cached }
        let buffer = try batch2GEMV.makeWeightBuffer(data)
        weightCache.batch2Weights[key] = buffer
        return buffer
    }

    private func convolveBatch(
        input: MTLBuffer, offsets: [Int], states: [MTLBuffer],
        weights: [Data], channels: [Int], command: MTLCommandBuffer
    ) throws -> [MTLBuffer] {
        guard offsets.count == states.count,
            offsets.count == weights.count,
            offsets.count == channels.count
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "GDP convolution batch dimensions do not match")
        }
        var outputs: [MTLBuffer] = []
        for index in offsets.indices {
            let weightBuffer = try scratchData(
                "conv.weight.\(index)", data: weights[index])
            let outBuffer = try scratchBuffer(
                "conv.output.\(index)",
                length: channels[index] * MemoryLayout<Float>.stride)
            do {
                try MetalOps.encodeGDNConvDecode(
                    context: context, commandBuffer: command,
                    x: input, xOffset: offsets[index] * 4,
                    state: states[index],
                    weightBF16: weightBuffer,
                    out: outBuffer, channels: channels[index])
            } catch {
                throw Mistral5NanoMetalError.commandFailed("\(error)")
            }
            outputs.append(outBuffer)
        }
        return outputs
    }

    private func scratchBuffer(_ key: String, length: Int) throws -> MTLBuffer {
        if let buffer = scratch[key], buffer.length >= length {
            return buffer
        }
        guard let buffer = context.device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate GDP attention scratch")
        }
        scratch[key] = buffer
        return buffer
    }

    private func scratchData(_ key: String, data: Data) throws -> MTLBuffer {
        let buffer = try scratchBuffer(key, length: data.count)
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, data.count > 0 else { return }
            memcpy(buffer.contents(), base, data.count)
        }
        return buffer
    }

    private func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
