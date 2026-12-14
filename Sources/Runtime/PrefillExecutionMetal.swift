import Foundation
import Metal
import MetalBackend

extension PrefillExecution {
    func metalQ8(
        context: MetalContext, tiles: Data, rows: Int, columns: Int, inputs: [[Float]]
    ) throws -> [[Float]] {
        let tileBuffer = try buffer([UInt8](tiles), context: context)
        let inputBuffer = try buffer(inputs.flatMap { $0 }, context: context)
        let outputBuffer = try context.makeSharedBuffer(byteCount: rows * inputs.count * 4, allowHeap: false)
        let command = try makeCommandBuffer(context: context)
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command, tiles: tileBuffer,
            x: inputBuffer, y: outputBuffer, rows: rows, cols: columns, tokenCount: inputs.count
        )
        try wait(command)
        let flat = floats(outputBuffer, count: rows * inputs.count).map { Float(Float16($0)) }
        return (0..<inputs.count).map { token in
            Array(flat[(token * rows)..<((token + 1) * rows)])
        }
    }

    func metalQ4(
        context: MetalContext, columns: Int, inputs: [[Float]],
        routes: [[UnshardedRoute]], experts: [Int: UnshardedRawExpert]
    ) throws -> [[Float]] {
        let routedIDs = Set(routes.flatMap { $0.map(\.expertID) })
        var slab = Data()
        var descriptors: [PrefillExpertSliceDescriptor] = []
        for expertID in routedIDs.sorted() {
            guard let expert = experts[expertID] else { continue }
            let channels = try channelCount(expert: expert, columns: columns)
            guard channels == 128 || channels == 192 else {
                throw PrefillExecutionUnsupported(reason: "Q4 channel count \(channels) is unsupported")
            }
            try validateExpert(expert, columns: columns, channels: channels)
            let gateUpOffset = slab.count
            let gate = try tensor(expert, "gate")
            let gateScales = try tensor(expert, "gate_scales")
            let gateBiases = try tensor(expert, "gate_biases")
            let up = try tensor(expert, "up")
            let upScales = try tensor(expert, "up_scales")
            let upBiases = try tensor(expert, "up_biases")
            for row in 0..<channels {
                slab.append(q4Row(gate, gateScales, gateBiases, row: row, columns: columns))
                slab.append(q4Row(up, upScales, upBiases, row: row, columns: columns))
            }
            let downOffset = slab.count
            slab.append(
                q4Matrix(
                    try tensor(expert, "down"), try tensor(expert, "down_scales"),
                    try tensor(expert, "down_biases"), rows: columns, columns: channels
                ))
            descriptors.append(
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: UInt64(gateUpOffset), downByteOffset: UInt64(downOffset),
                    expertID: UInt32(expertID), channelCount: UInt32(channels)
                ))
        }
        let plan = try PrefillExpertBatchPlan(
            tokenRoutes: routes.map { tokenRoutes in
                tokenRoutes.map {
                    PrefillExpertRoute(expertID: UInt32($0.expertID), routingWeight: $0.weight)
                }
            },
            availableSlices: descriptors
        )
        let batch = try PrefillExpertBatchBuffers(context: context, plan: plan)
        let slabBuffer = try buffer([UInt8](slab), context: context)
        let inputBuffer = try buffer(inputs.flatMap { $0 }, context: context)
        let outputBuffer = try context.makeSharedBuffer(byteCount: inputs.count * columns * 4, allowHeap: false)
        let command = try makeCommandBuffer(context: context)
        try MetalOps.encodeSlicedQ4ExpertBatch(
            context: context, commandBuffer: command, slab: slabBuffer, batch: batch,
            x: inputBuffer, out: outputBuffer, hiddenDim: columns
        )
        try wait(command)
        let flat = floats(outputBuffer, count: inputs.count * columns).map { Float(Float16($0)) }
        return (0..<inputs.count).map { token in
            Array(flat[(token * columns)..<((token + 1) * columns)])
        }
    }

    private func validateExpert(
        _ expert: UnshardedRawExpert, columns: Int, channels: Int
    ) throws {
        let gateUpWeights = channels.multipliedReportingOverflow(by: columns / 2)
        let gateUpAffine = channels.multipliedReportingOverflow(by: (columns / 64) * 2)
        let downWeights = columns.multipliedReportingOverflow(by: channels / 2)
        let downAffine = columns.multipliedReportingOverflow(by: (channels / 64) * 2)
        guard !gateUpWeights.overflow, !gateUpAffine.overflow, !downWeights.overflow, !downAffine.overflow else {
            throw PrefillExecutionError.invalidShape("Q4 tensor size")
        }
        for stem in ["gate", "up"] {
            guard expert.tensors[stem]?.count == gateUpWeights.partialValue,
                expert.tensors["\(stem)_scales"]?.count == gateUpAffine.partialValue,
                expert.tensors["\(stem)_biases"]?.count == gateUpAffine.partialValue
            else { throw PrefillExecutionError.invalidShape("Q4 \(stem) tensor size") }
        }
        guard expert.tensors["down"]?.count == downWeights.partialValue,
            expert.tensors["down_scales"]?.count == downAffine.partialValue,
            expert.tensors["down_biases"]?.count == downAffine.partialValue
        else { throw PrefillExecutionError.invalidShape("Q4 down tensor size") }
    }

    private func channelCount(expert: UnshardedRawExpert, columns: Int) throws -> Int {
        let scales = try tensor(expert, "gate_scales")
        let divisor = (columns / 64) * 2
        guard scales.count % divisor == 0 else {
            throw PrefillExecutionError.invalidShape("Q4 gate scales")
        }
        return scales.count / divisor
    }

    private func tensor(_ expert: UnshardedRawExpert, _ name: String) throws -> Data {
        guard let value = expert.tensors[name] else {
            throw PrefillExecutionError.invalidShape("missing Q4 \(name)")
        }
        return value
    }

    private func q4Matrix(
        _ weights: Data, _ scales: Data, _ biases: Data, rows: Int, columns: Int
    ) -> Data {
        (0..<rows).reduce(into: Data()) { result, row in
            result.append(q4Row(weights, scales, biases, row: row, columns: columns))
        }
    }

    private func q4Row(
        _ weights: Data, _ scales: Data, _ biases: Data, row: Int, columns: Int
    ) -> Data {
        let groups = columns / 64
        let weightStart = row * groups * 32
        let affineStart = row * groups * 2
        var result = Data(capacity: groups * 36)
        for group in 0..<groups {
            let weight = weightStart + group * 32
            let affine = affineStart + group * 2
            result.append(weights.subdata(in: weight..<(weight + 32)))
            result.append(scales.subdata(in: affine..<(affine + 2)))
            result.append(biases.subdata(in: affine..<(affine + 2)))
        }
        return result
    }

    private func makeCommandBuffer(context: MetalContext) throws -> MTLCommandBuffer {
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw MetalBackendError.commandQueueCreationFailed
        }
        return command
    }

    private func wait(_ command: MTLCommandBuffer) throws {
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw PrefillExecutionError.invalidShape("Metal command did not complete")
        }
    }

    private func buffer<T>(_ values: [T], context: MetalContext) throws -> MTLBuffer {
        let result = try context.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride, allowHeap: false)
        values.withUnsafeBytes {
            UnsafeMutableRawBufferPointer(start: result.contents(), count: result.length).copyMemory(from: $0)
        }
        return result
    }

    private func floats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
