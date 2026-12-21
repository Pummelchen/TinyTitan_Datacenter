import Foundation
import Metal
import MetalBackend
import Package

/// Shared batch-2 final readout + LM head. Both requests' final streams are
/// normalized independently, then the two hidden vectors are multiplied against
/// one LM-head weight read with the batch2 GEMV kernel.
public final class Mistral5NanoBatch2LMHead {
    private let context: MetalContext
    private let readout: Mistral5NanoFinalReadout
    private let gemv: Mistral5NanoBatch2GEMV
    private let weightBuffer: MTLBuffer
    private let weightBF16: Data
    public let rows: Int
    public let columns: Int

    public init(
        context: MetalContext, topLevel: Mistral5NanoTopLevelWeights
    ) throws {
        self.context = context
        self.readout = try Mistral5NanoFinalReadout(context: context)
        self.gemv = try Mistral5NanoBatch2GEMV(context: context)
        self.weightBF16 = topLevel.lmHead.weightBF16
        self.weightBuffer = try gemv.makeWeightBuffer(topLevel.lmHead.weightBF16)
        self.rows = topLevel.lmHead.localRows
        self.columns = Mistral5NanoModelGeometry.hiddenSize
        self.topLevel = topLevel
    }

    private let topLevel: Mistral5NanoTopLevelWeights

    public func logits(
        streamsA: Data, streamsB: Data
    ) throws -> (a: [Float], b: [Float]) {
        guard let command = context.commandQueue.makeCommandBuffer(),
            let outputA = context.device.makeBuffer(
                length: rows * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let outputB = context.device.makeBuffer(
                length: rows * MemoryLayout<Float>.stride,
                options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-2 LM-head buffers")
        }
        let hiddenA = try readout.encodeRead(
            streams: streamsA, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm, command: command)
        let hiddenB = try readout.encodeRead(
            streams: streamsB, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm, command: command)
        try gemv.encodeGEMV(
            weights: weightBuffer,
            inputA: hiddenA, inputB: hiddenB,
            outputA: outputA, outputB: outputB,
            rows: rows, columns: columns, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-2 LM-head command failed")
        let pointerA = outputA.contents().bindMemory(
            to: Float.self, capacity: rows)
        let pointerB = outputB.contents().bindMemory(
            to: Float.self, capacity: rows)
        return (
            Array(UnsafeBufferPointer(start: pointerA, count: rows)),
            Array(UnsafeBufferPointer(start: pointerB, count: rows))
        )
    }
}

/// Two-thread rendezvous for the shared batch-2 LM head.
public final class Mistral5NanoPairedLogitsCoordinator: @unchecked Sendable {
    private let batch: Mistral5NanoBatch2LMHead
    private let condition = NSCondition()
    private var pending: [Data?] = [nil, nil]
    private var results: [[Float]?] = [nil, nil]
    private var errors: [Error?] = [nil, nil]

    public init(batch: Mistral5NanoBatch2LMHead) {
        self.batch = batch
    }

    public func logits(slot: Int, streams: Data) throws -> [Float] {
        precondition(slot == 0 || slot == 1)
        condition.lock()
        if let other = pending[1 - slot] {
            let first = slot == 0 ? streams : other
            let second = slot == 0 ? other : streams
            pending[slot] = nil
            pending[1 - slot] = nil
            condition.unlock()
            do {
                let output = try batch.logits(streamsA: first, streamsB: second)
                condition.lock()
                results[0] = output.a
                results[1] = output.b
                results[slot] = nil
                condition.broadcast()
                condition.unlock()
                return slot == 0 ? output.a : output.b
            } catch {
                condition.lock()
                errors[0] = error
                errors[1] = error
                errors[slot] = nil
                condition.broadcast()
                condition.unlock()
                throw error
            }
        } else {
            pending[slot] = streams
            condition.broadcast()
            while results[slot] == nil && errors[slot] == nil {
                condition.wait()
            }
            let result = results[slot]
            let error = errors[slot]
            results[slot] = nil
            errors[slot] = nil
            condition.unlock()
            if let error { throw error }
            guard let result else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "paired LM head returned no result")
            }
            return result
        }
    }
}
