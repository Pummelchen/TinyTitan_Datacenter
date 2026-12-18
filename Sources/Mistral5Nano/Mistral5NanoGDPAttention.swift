import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoGDPAttentionWeights: Sendable {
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
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.woGate = woGate
        self.qConv = qConv
        self.kConv = kConv
        self.vConv = vConv
        self.wBeta = wBeta
        self.wDecay = wDecay
        self.aLog = aLog
        self.dtBias = dtBias
        self.oNorm = oNorm
    }
}

/// One-rank GDP attention decode. The returned hidden vector is the local
/// `o_proj` partial and must be summed across the four ranks.
public final class Mistral5NanoGDPAttention {
    private let context: MetalContext
    private let linear: Mistral5NanoBF16LinearKernel
    private let gdp: Mistral5NanoGDPKernel
    private let qConvState: MTLBuffer
    private let kConvState: MTLBuffer
    private let vConvState: MTLBuffer
    private let recurrentState: MTLBuffer

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.context = resolved
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.gdp = try Mistral5NanoGDPKernel()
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

        let projections = try linear.gemvBatch(
            weights: [
                weights.wq, weights.wk, weights.wv, weights.woGate,
                weights.wDecay, weights.wBeta,
            ],
            input: input,
            rows: [
                qDim, kDim, vDim, outDim,
                localValueHeads, localValueHeads * householders,
            ])
        let qProjection = projections[0]
        let kProjection = projections[1]
        let vProjection = projections[2]
        let gate = projections[3]
        let decayLogits = projections[4]
        let betaLogits = projections[5]

        let convolutions = try convolveBatch(
            inputs: [qProjection, kProjection, vProjection],
            states: [qConvState, kConvState, vConvState],
            weights: [weights.qConv, weights.kConv, weights.vConv],
            channels: [qDim, kDim, vDim])
        let qConv = convolutions[0]
        let kConv = convolutions[1]
        let vConv = convolutions[2]
        let prepared = try gdp.prepare(
            qConv: qConv, kConv: kConv, vConv: vConv,
            decayLogits: decayLogits, betaLogits: betaLogits,
            aLogBF16: weights.aLog, dtBiasBF16: weights.dtBias)
        let deltaOut = try runDelta(
            prepared: prepared, localHeads: localValueHeads, keyDim: keyDim,
            valueDim: valueDim, householders: householders)
        let command = try linear.makeCommandBuffer()
        let normedBuffer = try gdp.encodeGatedNorm(
            y: deltaOut, gate: gate, weightBF16: weights.oNorm,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            command: command)
        let outputBuffer = try linear.makeSharedBuffer(
            length: hidden * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.wo, inputBuffer: normedBuffer,
            outputBuffer: outputBuffer, rows: hidden, columns: outDim,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "GDP output command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: hidden)
        return Array(UnsafeBufferPointer(start: pointer, count: hidden))
    }

    private func convolveBatch(
        inputs: [[Float]], states: [MTLBuffer], weights: [Data],
        channels: [Int]
    ) throws -> [[Float]] {
        guard inputs.count == states.count,
            inputs.count == weights.count,
            inputs.count == channels.count
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "GDP convolution batch dimensions do not match")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate GDP conv command")
        }
        var outputs: [MTLBuffer] = []
        for index in inputs.indices {
            let xBuffer = makeBuffer(inputs[index])
            let weightBuffer = makeBuffer(weights[index])
            guard let outBuffer = context.device.makeBuffer(
                length: inputs[index].count * MemoryLayout<Float>.stride,
                options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate GDP conv output")
            }
            do {
                try MetalOps.encodeGDNConvDecode(
                    context: context, commandBuffer: command,
                    x: xBuffer, state: states[index], weightBF16: weightBuffer,
                    out: outBuffer, channels: channels[index])
            } catch {
                throw Mistral5NanoMetalError.commandFailed("\(error)")
            }
            outputs.append(outBuffer)
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "GDP conv command failed")
        }
        return inputs.indices.map { index in
            readFloats(outputs[index], count: inputs[index].count)
        }
    }

    private func runDelta(
        prepared: Mistral5NanoGDPPrepOutput,
        localHeads: Int, keyDim: Int, valueDim: Int, householders: Int
    ) throws -> [Float] {
        guard prepared.keys.count == householders * localHeads * keyDim,
            prepared.values.count == householders * localHeads * valueDim,
            prepared.decay.count == householders * localHeads,
            prepared.beta.count == householders * localHeads,
            prepared.query.count == localHeads * keyDim
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid GDP prep layout")
        }
        let q = makeBuffer(prepared.query)
        let zeroQ = makeBuffer([Float](repeating: 0, count: localHeads * keyDim))
        let keys = makeBuffer(prepared.keys)
        let values = makeBuffer(prepared.values)
        let decay = makeBuffer(prepared.decay)
        let beta = makeBuffer(prepared.beta)
        guard let y = context.device.makeBuffer(
            length: localHeads * valueDim * MemoryLayout<Float>.stride,
            options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate GDP delta output")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed("cannot create GDP delta command")
        }
        for update in 0..<householders {
            do {
                try MetalOps.encodeGDNDeltaDecode(
                    context: context, commandBuffer: command,
                    q: update == householders - 1 ? q : zeroQ,
                    k: keys, kOffset: update * localHeads * keyDim * 4,
                    v: values, vOffset: update * localHeads * valueDim * 4,
                    decay: decay, decayOffset: update * localHeads * 4,
                    beta: beta, betaOffset: update * localHeads * 4,
                    state: recurrentState, y: y,
                    localHeads: localHeads, keyDim: keyDim,
                    valueDim: valueDim, qkRepeat: 1)
            } catch {
                throw Mistral5NanoMetalError.commandFailed("\(error)")
            }
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "GDP delta command failed")
        }
        return readFloats(y, count: localHeads * valueDim)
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

    private func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
