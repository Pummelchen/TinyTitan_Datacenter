import Darwin
import Foundation
import Metal
import MetalBackend
import Package

public enum Mistral5NanoMetalError: Error, CustomStringConvertible, Sendable {
    case noDevice
    case invalidBuffer(String)
    case commandFailed(String)
    case missingFunction(String)
    case shaderCompilation(String)

    public var description: String {
        switch self {
        case .noDevice:
            return "no Metal device available"
        case .invalidBuffer(let message):
            return "invalid Metal buffer: \(message)"
        case .commandFailed(let message):
            return "Metal command failed: \(message)"
        case .missingFunction(let name):
            return "Metal function not found: \(name)"
        case .shaderCompilation(let message):
            return "Metal shader compilation failed: \(message)"
        }
    }
}

/// Standalone Metal execution of one native-MXFP4 expert record.
///
/// Input is the MoE latent vector (768 floats). The kernel runs:
/// `w1` (1024×768) -> clamped squared ReLU -> `w2` (768×1024).
/// The two projections are separate command buffers in this first correctness
/// pass; this is intentionally not the final latency-optimized schedule.
public final class Mistral5NanoExpertKernel {
    private let context: MetalContext
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let w1Pipeline: MTLComputePipelineState
    private let w2Pipeline: MTLComputePipelineState
    private let topK1Pipeline: MTLComputePipelineState
    private let topK2Pipeline: MTLComputePipelineState
    private let topKReducePipeline: MTLComputePipelineState
    private let topK1SplitPipeline: MTLComputePipelineState
    private let topK1SubgroupPipeline: MTLComputePipelineState
    private let topK1SubgroupExactPipeline: MTLComputePipelineState
    private let topK1Exact6Pipeline: MTLComputePipelineState
    private let topK2SplitPipeline: MTLComputePipelineState
    private let topK2ReduceSplitPipeline: MTLComputePipelineState
    private let inputBuffer: MTLBuffer
    private let weightsBuffer: MTLBuffer
    private let intermediateBuffer: MTLBuffer
    private let expertOutputBuffer: MTLBuffer
    private let outputBuffer: MTLBuffer
    private let recordSlotBuffers: [MTLBuffer]
    private struct RecordBufferEntry {
        let address: Int
        let length: Int
        let buffer: MTLBuffer
    }
    private var recordBuffers: [RecordBufferEntry] = []

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.context = resolved
        let device = resolved.device
        let queue = resolved.specCommandQueue
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        self.device = device
        self.queue = queue
        self.w1Pipeline = try Self.makePipeline(
            device: device, library: library, name: "mxfp4_w1_activation")
        self.w2Pipeline = try Self.makePipeline(
            device: device, library: library, name: "mxfp4_w2")
        self.topK1Pipeline = try Self.makePipeline(
            device: device, library: library, name: "mxfp4_topk_w1_activation")
        self.topK2Pipeline = try Self.makePipeline(
            device: device, library: library, name: "mxfp4_topk_w2")
        self.topKReducePipeline = try Self.makePipeline(
            device: device, library: library, name: "mxfp4_topk_reduce")
        self.topK1SplitPipeline = try Self.makePipeline(
            device: device, library: library,
            name: "mxfp4_topk_w1_activation_split")
        self.topK1SubgroupPipeline = try Self.makePipeline(
            device: device, library: library,
            name: "mxfp4_topk_w1_activation_split8")
        self.topK1SubgroupExactPipeline = try Self.makePipeline(
            device: device, library: library,
            name: "mxfp4_topk_w1_activation_split8exact")
        self.topK1Exact6Pipeline = try Self.makePipeline(
            device: device, library: library,
            name: "mxfp4_topk_w1_activation_split6exact")
        self.topK2SplitPipeline = try Self.makePipeline(
            device: device, library: library, name: "mxfp4_topk_w2_split")
        self.topK2ReduceSplitPipeline = try Self.makePipeline(
            device: device, library: library,
            name: "mxfp4_topk_w2_reduce_split")
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard let inputBuffer = device.makeBuffer(
                length: Mistral5NanoExpertWeights.w1Columns
                    * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let weightsBuffer = device.makeBuffer(
                length: topK * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let intermediateBuffer = device.makeBuffer(
                length: topK * Mistral5NanoExpertWeights.w1Rows
                    * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let expertOutputBuffer = device.makeBuffer(
                length: topK * Mistral5NanoExpertWeights.w2Rows
                    * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let outputBuffer = device.makeBuffer(
                length: Mistral5NanoExpertWeights.w2Rows
                    * MemoryLayout<Float>.stride,
                options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate persistent expert scratch buffers")
        }
        let recordBytes = Int(Mistral5NanoLayout.expertRecordBytes)
        var slots: [MTLBuffer] = []
        for _ in 0..<topK {
            guard let slot = device.makeBuffer(
                length: recordBytes, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate persistent expert record slots")
            }
            slots.append(slot)
        }
        self.inputBuffer = inputBuffer
        self.weightsBuffer = weightsBuffer
        self.intermediateBuffer = intermediateBuffer
        self.expertOutputBuffer = expertOutputBuffer
        self.outputBuffer = outputBuffer
        self.recordSlotBuffers = slots
    }

    public func forward(record: Data, input: [Float]) throws -> [Float] {
        guard record.count == Int(Mistral5NanoLayout.expertRecordBytes) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "expert record has \(record.count) bytes")
        }
        guard input.count == Mistral5NanoExpertWeights.w1Columns else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "input has \(input.count) elements, expected \(Mistral5NanoExpertWeights.w1Columns)")
        }
        let recordBuffer = makeRecordBuffer(record)
        copy(input, into: inputBuffer)

        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create expert command buffer")
        }
        try encode(
            pipeline: w1Pipeline,
            buffers: [(recordBuffer, 0), (inputBuffer, 1), (intermediateBuffer, 2)],
            rows: Mistral5NanoExpertWeights.w1Rows, command: command)
        try encode(
            pipeline: w2Pipeline,
            buffers: [(recordBuffer, 0), (intermediateBuffer, 1), (outputBuffer, 2)],
            rows: Mistral5NanoExpertWeights.w2Rows, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "expert command failed")
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: Mistral5NanoExpertWeights.w2Rows)
        return Array(UnsafeBufferPointer(start: pointer, count: Mistral5NanoExpertWeights.w2Rows))
    }

    public func forwardTopK(
        records: Data, weights: [Float], input: [Float]
    ) throws -> [Float] {
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard records.count == topK * Int(Mistral5NanoLayout.expertRecordBytes) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "top-k record table has \(records.count) bytes")
        }
        guard weights.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "top-k weight count is \(weights.count)")
        }
        guard input.count == Mistral5NanoExpertWeights.w1Columns else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "input has \(input.count) elements")
        }
        let recordsBuffer = makeRecordBuffer(records)
        copy(input, into: inputBuffer)
        copy(weights, into: weightsBuffer)

        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create top-k expert command buffer")
        }
        try encode(
            pipeline: topK1Pipeline,
            buffers: [(recordsBuffer, 0), (inputBuffer, 1), (intermediateBuffer, 2)],
            rows: topK * Mistral5NanoExpertWeights.w1Rows, command: command)
        try encode(
            pipeline: topK2Pipeline,
            buffers: [(recordsBuffer, 0), (intermediateBuffer, 1), (expertOutputBuffer, 2)],
            rows: topK * Mistral5NanoExpertWeights.w2Rows, command: command)
        try encode(
            pipeline: topKReducePipeline,
            buffers: [(expertOutputBuffer, 0), (weightsBuffer, 1), (outputBuffer, 2)],
            rows: Mistral5NanoExpertWeights.w2Rows, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "top-k expert command failed")
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: Mistral5NanoExpertWeights.w2Rows)
        return Array(UnsafeBufferPointer(start: pointer, count: Mistral5NanoExpertWeights.w2Rows))
    }

    public func forwardTopK(
        records: [Data], weights: [Float], input: [Float],
        useEventWait: Bool = true
    ) throws -> [Float] {
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard records.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "split top-k needs \(topK) records, got \(records.count)")
        }
        guard weights.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "top-k weight count is \(weights.count)")
        }
        guard input.count == Mistral5NanoExpertWeights.w1Columns else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "input has \(input.count) elements")
        }
        let recordBytes = Int(Mistral5NanoLayout.expertRecordBytes)
        let recordBuffers = try records.enumerated().map { index, record -> MTLBuffer in
            guard record.count == recordBytes else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "expert record has \(record.count) bytes, expected \(recordBytes)")
            }
            let slot = recordSlotBuffers[index]
            _ = record.withUnsafeBytes { raw in
                memcpy(slot.contents(), raw.baseAddress!, recordBytes)
            }
            return slot
        }
        copy(input, into: inputBuffer)
        copy(weights, into: weightsBuffer)
        guard let command = queue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate split top-k buffers")
        }
        var w1Buffers = recordBuffers.enumerated().map {
            ($0.element, $0.offset)
        }
        w1Buffers.append((inputBuffer, topK))
        w1Buffers.append((intermediateBuffer, topK + 1))
        let useExact6 = ProcessInfo.processInfo.environment[
            "TTDD_EXPERT_W1_SUBGROUP_EXACT6"] == "1"
        let useSubgroupExact = ProcessInfo.processInfo.environment[
            "TTDD_EXPERT_W1_SUBGROUP_EXACT"] == "1"
        let useSubgroup = ProcessInfo.processInfo.environment[
            "TTDD_EXPERT_W1_SUBGROUP"] == "1"
        let selectedPipeline: MTLComputePipelineState
        let rowsPerGroup: Int?
        if useExact6 {
            selectedPipeline = topK1Exact6Pipeline
            rowsPerGroup = 20
        } else if useSubgroupExact {
            selectedPipeline = topK1SubgroupExactPipeline
            rowsPerGroup = 16
        } else if useSubgroup {
            selectedPipeline = topK1SubgroupPipeline
            rowsPerGroup = 16
        } else {
            selectedPipeline = topK1SplitPipeline
            rowsPerGroup = nil
        }
        try encode(
            pipeline: selectedPipeline,
            buffers: w1Buffers,
            rows: topK * Mistral5NanoExpertWeights.w1Rows, command: command,
            warpPerRow: true, rowsPerGroup: rowsPerGroup)
        var w2Buffers = recordBuffers.enumerated().map {
            ($0.element, $0.offset)
        }
        w2Buffers.append((intermediateBuffer, topK))
        w2Buffers.append((weightsBuffer, topK + 1))
        w2Buffers.append((outputBuffer, topK + 2))
        try encode(
            pipeline: topK2ReduceSplitPipeline, buffers: w2Buffers,
            rows: Mistral5NanoExpertWeights.w2Rows, command: command,
            warpPerRow: true)
        if useEventWait {
            try Mistral5NanoCommandWait.commitAndSpin(
                command, context: context,
                failure: "split top-k command failed")
        } else {
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw Mistral5NanoMetalError.commandFailed(
                    command.error?.localizedDescription
                        ?? "split top-k command failed")
            }
        }
        withExtendedLifetime(recordBuffers) {}
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: Mistral5NanoExpertWeights.w2Rows)
        return Array(UnsafeBufferPointer(
            start: pointer, count: Mistral5NanoExpertWeights.w2Rows))
    }

    /// Executes top-k from preloaded private Metal buffers. The caller may
    /// arm the command buffer on a shared event signalled by an MTLIO load.
    public func forwardTopK(
        recordBuffers: [MTLBuffer], weights: [Float], input: [Float],
        waitForEvent: MTLSharedEvent? = nil, eventValue: UInt64 = 0
    ) throws -> [Float] {
        let topK = Mistral5NanoModelGeometry.topKExperts
        let recordBytes = Int(Mistral5NanoLayout.expertRecordBytes)
        guard recordBuffers.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "private top-k needs \(topK) buffers, got \(recordBuffers.count)")
        }
        guard recordBuffers.allSatisfy({ $0.length >= recordBytes }) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "private top-k record buffer is too small")
        }
        guard weights.count == topK,
            input.count == Mistral5NanoExpertWeights.w1Columns
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "private top-k input or weight shape is invalid")
        }
        copy(input, into: inputBuffer)
        copy(weights, into: weightsBuffer)
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create private top-k command buffer")
        }
        if let waitForEvent {
            command.encodeWaitForEvent(waitForEvent, value: eventValue)
        }
        var w1Buffers = recordBuffers.enumerated().map {
            ($0.element, $0.offset)
        }
        w1Buffers.append((inputBuffer, topK))
        w1Buffers.append((intermediateBuffer, topK + 1))
        try encode(
            pipeline: topK1SplitPipeline, buffers: w1Buffers,
            rows: topK * Mistral5NanoExpertWeights.w1Rows, command: command,
            warpPerRow: true)
        var w2Buffers = recordBuffers.enumerated().map {
            ($0.element, $0.offset)
        }
        w2Buffers.append((intermediateBuffer, topK))
        w2Buffers.append((weightsBuffer, topK + 1))
        w2Buffers.append((outputBuffer, topK + 2))
        try encode(
            pipeline: topK2ReduceSplitPipeline, buffers: w2Buffers,
            rows: Mistral5NanoExpertWeights.w2Rows, command: command,
            warpPerRow: true)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription
                    ?? "private top-k command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: Mistral5NanoExpertWeights.w2Rows)
        return Array(UnsafeBufferPointer(
            start: pointer, count: Mistral5NanoExpertWeights.w2Rows))
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }

    private func copy(_ values: [Float], into buffer: MTLBuffer) {
        values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return }
            memcpy(buffer.contents(), base, raw.count)
        }
    }

    private func makeRecordBuffer(_ records: Data) -> MTLBuffer {
        let pageSize = Int(getpagesize())
        let address = records.withUnsafeBytes {
            $0.baseAddress.map { Int(bitPattern: $0) }
        }
        if let address, address % pageSize == 0,
            records.count % pageSize == 0,
            let pointer = UnsafeMutableRawPointer(bitPattern: address),
            let buffer = device.makeBuffer(
                bytesNoCopy: pointer, length: records.count,
                options: .storageModeShared, deallocator: nil)
        {
            return buffer
        }
        return makeBuffer(records)
    }

    private func cachedRecordBuffer(_ record: Data) -> MTLBuffer {
        let pageSize = Int(getpagesize())
        let address = record.withUnsafeBytes {
            $0.baseAddress.map { Int(bitPattern: $0) }
        }
        guard let address, address % pageSize == 0,
            record.count % pageSize == 0
        else {
            return makeRecordBuffer(record)
        }
        if let existing = recordBuffers.first(where: {
            $0.address == address && $0.length == record.count
        }) {
            return existing.buffer
        }
        guard let pointer = UnsafeMutableRawPointer(bitPattern: address),
            let buffer = device.makeBuffer(
                bytesNoCopy: pointer, length: record.count,
                options: .storageModeShared, deallocator: nil)
        else {
            return makeRecordBuffer(record)
        }
        if recordBuffers.count >= Mistral5NanoModelGeometry.topKExperts {
            recordBuffers.removeFirst()
        }
        recordBuffers.append(
            RecordBufferEntry(
                address: address, length: record.count, buffer: buffer))
        return buffer
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }

    private func encode(
        pipeline: MTLComputePipelineState,
        buffers: [(MTLBuffer, Int)],
        rows: Int,
        command: MTLCommandBuffer,
        warpPerRow: Bool = false,
        rowsPerGroup: Int? = nil
    ) throws {
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.commandFailed("cannot create expert encoder")
        }
        encoder.setComputePipelineState(pipeline)
        for (buffer, index) in buffers {
            encoder.setBuffer(buffer, offset: 0, index: index)
        }
        let threadsPerGroup = warpPerRow
            ? MTLSize(width: 128, height: 1, depth: 1)
            : MTLSize(width: 64, height: 1, depth: 1)
        let groups = rowsPerGroup.map { count in
            MTLSize(width: (rows + count - 1) / count, height: 1, depth: 1)
        } ?? (warpPerRow
            ? MTLSize(width: (rows + 3) / 4, height: 1, depth: 1)
            : MTLSize(width: (rows + 63) / 64, height: 1, depth: 1))
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
    }

    private static func makePipeline(
        device: MTLDevice, library: MTLLibrary, name: String
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw Mistral5NanoMetalError.missingFunction(name)
        }
        do {
            return try device.makeComputePipelineState(function: function)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float mxfp4_value(uint code) {
            const float table[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            return table[code & 15u];
        }

        inline float e8m0_scale(uchar exponent) {
            return as_type<float>(uint(exponent) << 23);
        }

        kernel void mxfp4_w1_activation(
            device const uchar* record [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device float* y [[buffer(2)]],
            uint row [[thread_position_in_grid]])
        {
            if (row >= 1024u) return;
            const uint base = row * 24u * 17u;
            float acc = 0.0f;
            for (uint block = 0u; block < 24u; ++block) {
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(record[offset + 16u]);
                const uint xBase = block * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                    acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                }
            }
            const float clamped = 16.0f * tanh(acc * (1.0f / 16.0f));
            const float relu = max(0.0f, clamped);
            y[row] = relu * relu;
        }

        kernel void mxfp4_w2(
            device const uchar* record [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device float* y [[buffer(2)]],
            uint row [[thread_position_in_grid]])
        {
            if (row >= 768u) return;
            const uint base = 417792u + row * 32u * 17u;
            float acc = 0.0f;
            for (uint block = 0u; block < 32u; ++block) {
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(record[offset + 16u]);
                const uint xBase = block * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                    acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                }
            }
            y[row] = acc;
        }

        kernel void mxfp4_topk_w1_activation(
            device const uchar* records [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device float* y [[buffer(2)]],
            uint row [[thread_position_in_grid]])
        {
            const uint slot = row / 1024u;
            const uint localRow = row % 1024u;
            const uint recordBase = slot * 835584u;
            const uint base = recordBase + localRow * 24u * 17u;
            float acc = 0.0f;
            for (uint block = 0u; block < 24u; ++block) {
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(records[offset + 16u]);
                const uint xBase = block * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = records[offset + j];
                    acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                    acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                }
            }
            const float clamped = 16.0f * tanh(acc * (1.0f / 16.0f));
            const float relu = max(0.0f, clamped);
            y[row] = relu * relu;
        }

        kernel void mxfp4_topk_w2(
            device const uchar* records [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device float* y [[buffer(2)]],
            uint row [[thread_position_in_grid]])
        {
            const uint slot = row / 768u;
            const uint localRow = row % 768u;
            const uint recordBase = slot * 835584u + 417792u;
            const uint base = recordBase + localRow * 32u * 17u;
            const uint xBase = slot * 1024u;
            float acc = 0.0f;
            for (uint block = 0u; block < 32u; ++block) {
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(records[offset + 16u]);
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = records[offset + j];
                    acc = fma(
                        mxfp4_value(uint(b & 15u)) * scale,
                        x[xBase + block * 32u + j * 2u], acc);
                    acc = fma(
                        mxfp4_value(uint(b >> 4)) * scale,
                        x[xBase + block * 32u + j * 2u + 1u], acc);
                }
            }
            y[row] = acc;
        }

        kernel void mxfp4_topk_reduce(
            device const float* expertOutputs [[buffer(0)]],
            device const float* weights [[buffer(1)]],
            device float* y [[buffer(2)]],
            uint row [[thread_position_in_grid]])
        {
            if (row >= 768u) return;
            float acc = 0.0f;
            for (uint slot = 0u; slot < 10u; ++slot) {
                acc = fma(expertOutputs[slot * 768u + row], weights[slot], acc);
            }
            y[row] = acc;
        }

        kernel void mxfp4_topk_w1_activation_split(
            device const uchar* r0 [[buffer(0)]],
            device const uchar* r1 [[buffer(1)]],
            device const uchar* r2 [[buffer(2)]],
            device const uchar* r3 [[buffer(3)]],
            device const uchar* r4 [[buffer(4)]],
            device const uchar* r5 [[buffer(5)]],
            device const uchar* r6 [[buffer(6)]],
            device const uchar* r7 [[buffer(7)]],
            device const uchar* r8 [[buffer(8)]],
            device const uchar* r9 [[buffer(9)]],
            device const float* x [[buffer(10)]],
            device float* y [[buffer(11)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row = tgid * 4u + simd_id;
            if (row >= 10240u) return;
            const uint slot = row / 1024u;
            const uint localRow = row % 1024u;
            device const uchar* record = r0;
            if (slot == 1u) record = r1;
            else if (slot == 2u) record = r2;
            else if (slot == 3u) record = r3;
            else if (slot == 4u) record = r4;
            else if (slot == 5u) record = r5;
            else if (slot == 6u) record = r6;
            else if (slot == 7u) record = r7;
            else if (slot == 8u) record = r8;
            else if (slot == 9u) record = r9;
            const uint base = localRow * 24u * 17u;
            float acc = 0.0f;
            if (simd_lane < 24u) {
                const uint block = simd_lane;
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(record[offset + 16u]);
                const uint xBase = block * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                    acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                const float clamped = 16.0f * tanh(acc * (1.0f / 16.0f));
                const float relu = max(0.0f, clamped);
                y[row] = relu * relu;
            }
        }

        kernel void mxfp4_topk_w1_activation_split8(
            device const uchar* r0 [[buffer(0)]],
            device const uchar* r1 [[buffer(1)]],
            device const uchar* r2 [[buffer(2)]],
            device const uchar* r3 [[buffer(3)]],
            device const uchar* r4 [[buffer(4)]],
            device const uchar* r5 [[buffer(5)]],
            device const uchar* r6 [[buffer(6)]],
            device const uchar* r7 [[buffer(7)]],
            device const uchar* r8 [[buffer(8)]],
            device const uchar* r9 [[buffer(9)]],
            device const float* x [[buffer(10)]],
            device float* y [[buffer(11)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            const uint subgroup = tid / 8u;
            const uint lane = tid % 8u;
            const uint row = tgid * 16u + subgroup;
            const uint slot = row / 1024u;
            const uint localRow = row % 1024u;
            device const uchar* record = r0;
            if (slot == 1u) record = r1;
            else if (slot == 2u) record = r2;
            else if (slot == 3u) record = r3;
            else if (slot == 4u) record = r4;
            else if (slot == 5u) record = r5;
            else if (slot == 6u) record = r6;
            else if (slot == 7u) record = r7;
            else if (slot == 8u) record = r8;
            else if (slot == 9u) record = r9;
            const uint base = localRow * 24u * 17u;
            float acc = 0.0f;
            for (uint iteration = 0u; iteration < 3u; ++iteration) {
                const uint block = lane + iteration * 8u;
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(record[offset + 16u]);
                const uint xBase = block * 32u;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                    acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                }
            }
            threadgroup float partial[128];
            partial[tid] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                const uint first = subgroup * 8u;
                float sum = 0.0f;
                for (uint k = 0u; k < 8u; ++k) sum += partial[first + k];
                const float clamped = 16.0f * tanh(sum * (1.0f / 16.0f));
                const float relu = max(0.0f, clamped);
                y[row] = relu * relu;
            }
        }

        kernel void mxfp4_topk_w1_activation_split8exact(
            device const uchar* r0 [[buffer(0)]],
            device const uchar* r1 [[buffer(1)]],
            device const uchar* r2 [[buffer(2)]],
            device const uchar* r3 [[buffer(3)]],
            device const uchar* r4 [[buffer(4)]],
            device const uchar* r5 [[buffer(5)]],
            device const uchar* r6 [[buffer(6)]],
            device const uchar* r7 [[buffer(7)]],
            device const uchar* r8 [[buffer(8)]],
            device const uchar* r9 [[buffer(9)]],
            device const float* x [[buffer(10)]],
            device float* y [[buffer(11)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            const uint subgroup = tid / 8u;
            const uint lane = tid % 8u;
            const uint row = tgid * 16u + subgroup;
            const uint slot = row / 1024u;
            const uint localRow = row % 1024u;
            device const uchar* record = r0;
            if (slot == 1u) record = r1;
            else if (slot == 2u) record = r2;
            else if (slot == 3u) record = r3;
            else if (slot == 4u) record = r4;
            else if (slot == 5u) record = r5;
            else if (slot == 6u) record = r6;
            else if (slot == 7u) record = r7;
            else if (slot == 8u) record = r8;
            else if (slot == 9u) record = r9;
            const uint base = localRow * 24u * 17u;
            threadgroup float values[16 * 32];
            const uint rowBase = subgroup * 32u;
            for (uint iteration = 0u; iteration < 3u; ++iteration) {
                const uint block = lane + iteration * 8u;
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(record[offset + 16u]);
                const uint xBase = block * 32u;
                float acc = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                    acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                }
                values[rowBase + block] = acc;
            }
            for (uint block = 24u; block < 32u; ++block) values[rowBase + block] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                float vals[32];
                for (uint i = 0u; i < 32u; ++i) vals[i] = values[rowBase + i];
                uint n = 32u;
                while (n > 1u) {
                    const uint halfN = n / 2u;
                    for (uint i = 0u; i < halfN; ++i) vals[i] = vals[i * 2u] + vals[i * 2u + 1u];
                    n = halfN;
                }
                const float clamped = 16.0f * tanh(vals[0] * (1.0f / 16.0f));
                const float relu = max(0.0f, clamped);
                y[row] = relu * relu;
            }
        }

        kernel void mxfp4_topk_w1_activation_split6exact(
            device const uchar* r0 [[buffer(0)]],
            device const uchar* r1 [[buffer(1)]],
            device const uchar* r2 [[buffer(2)]],
            device const uchar* r3 [[buffer(3)]],
            device const uchar* r4 [[buffer(4)]],
            device const uchar* r5 [[buffer(5)]],
            device const uchar* r6 [[buffer(6)]],
            device const uchar* r7 [[buffer(7)]],
            device const uchar* r8 [[buffer(8)]],
            device const uchar* r9 [[buffer(9)]],
            device const float* x [[buffer(10)]],
            device float* y [[buffer(11)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            const uint lane = tid % 32u;
            const uint warp = tid / 32u;
            const uint groupLane = lane % 6u;
            const uint rowInWarp = lane / 6u;
            const uint row = tgid * 20u + warp * 5u + rowInWarp;
            float group = 0.0f;
            if (lane < 30u) {
                const uint slot = row / 1024u;
                const uint localRow = row % 1024u;
                device const uchar* record = r0;
                if (slot == 1u) record = r1;
                else if (slot == 2u) record = r2;
                else if (slot == 3u) record = r3;
                else if (slot == 4u) record = r4;
                else if (slot == 5u) record = r5;
                else if (slot == 6u) record = r6;
                else if (slot == 7u) record = r7;
                else if (slot == 8u) record = r8;
                else if (slot == 9u) record = r9;
                const uint base = localRow * 24u * 17u;
                float blockAcc[4];
                for (uint r = 0u; r < 4u; ++r) {
                    const uint block = groupLane * 4u + r;
                    const uint offset = base + block * 17u;
                    const float scale = e8m0_scale(record[offset + 16u]);
                    const uint xBase = block * 32u;
                    float acc = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        const uchar b = record[offset + j];
                        acc = fma(mxfp4_value(uint(b & 15u)) * scale, x[xBase + j * 2u], acc);
                        acc = fma(mxfp4_value(uint(b >> 4)) * scale, x[xBase + j * 2u + 1u], acc);
                    }
                    blockAcc[r] = acc;
                }
                const float s01 = precise::fma(1.0f, blockAcc[0], blockAcc[1]);
                const float s23 = precise::fma(1.0f, blockAcc[2], blockAcc[3]);
                group = precise::fma(1.0f, s01, s23);
            }
            const uint shuffleBase = min(rowInWarp, 4u) * 6u;
            const float g0 = simd_shuffle(group, shuffleBase + 0u);
            const float g1 = simd_shuffle(group, shuffleBase + 1u);
            const float g2 = simd_shuffle(group, shuffleBase + 2u);
            const float g3 = simd_shuffle(group, shuffleBase + 3u);
            const float g4 = simd_shuffle(group, shuffleBase + 4u);
            const float g5 = simd_shuffle(group, shuffleBase + 5u);
            if (lane < 30u && groupLane == 0u) {
                const float u0 = precise::fma(1.0f, g0, g1);
                const float u1 = precise::fma(1.0f, g2, g3);
                const float u2 = precise::fma(1.0f, g4, g5);
                const float w0 = precise::fma(1.0f, u0, u1);
                const float total = precise::fma(1.0f, w0, u2);
                const float clamped = 16.0f * tanh(total * (1.0f / 16.0f));
                const float relu = max(0.0f, clamped);
                y[row] = relu * relu;
            }
        }

        kernel void mxfp4_topk_w2_split(
            device const uchar* r0 [[buffer(0)]],
            device const uchar* r1 [[buffer(1)]],
            device const uchar* r2 [[buffer(2)]],
            device const uchar* r3 [[buffer(3)]],
            device const uchar* r4 [[buffer(4)]],
            device const uchar* r5 [[buffer(5)]],
            device const uchar* r6 [[buffer(6)]],
            device const uchar* r7 [[buffer(7)]],
            device const uchar* r8 [[buffer(8)]],
            device const uchar* r9 [[buffer(9)]],
            device const float* x [[buffer(10)]],
            device float* y [[buffer(11)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row = tgid * 4u + simd_id;
            if (row >= 7680u) return;
            const uint slot = row / 768u;
            const uint localRow = row % 768u;
            device const uchar* record = r0;
            if (slot == 1u) record = r1;
            else if (slot == 2u) record = r2;
            else if (slot == 3u) record = r3;
            else if (slot == 4u) record = r4;
            else if (slot == 5u) record = r5;
            else if (slot == 6u) record = r6;
            else if (slot == 7u) record = r7;
            else if (slot == 8u) record = r8;
            else if (slot == 9u) record = r9;
            const uint base = 417792u + localRow * 32u * 17u;
            const uint xBase = slot * 1024u;
            float acc = 0.0f;
            const uint block = simd_lane;
            const uint offset = base + block * 17u;
            const float scale = e8m0_scale(record[offset + 16u]);
            for (uint j = 0u; j < 16u; ++j) {
                const uchar b = record[offset + j];
                acc = fma(
                    mxfp4_value(uint(b & 15u)) * scale,
                    x[xBase + block * 32u + j * 2u], acc);
                acc = fma(
                    mxfp4_value(uint(b >> 4)) * scale,
                    x[xBase + block * 32u + j * 2u + 1u], acc);
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) y[row] = acc;
        }

        kernel void mxfp4_topk_w2_reduce_split(
            device const uchar* r0 [[buffer(0)]],
            device const uchar* r1 [[buffer(1)]],
            device const uchar* r2 [[buffer(2)]],
            device const uchar* r3 [[buffer(3)]],
            device const uchar* r4 [[buffer(4)]],
            device const uchar* r5 [[buffer(5)]],
            device const uchar* r6 [[buffer(6)]],
            device const uchar* r7 [[buffer(7)]],
            device const uchar* r8 [[buffer(8)]],
            device const uchar* r9 [[buffer(9)]],
            device const float* x [[buffer(10)]],
            device const float* weights [[buffer(11)]],
            device float* y [[buffer(12)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row = tgid * 4u + simd_id;
            if (row >= 768u) return;
            const uint block = simd_lane;
            const uint base = 417792u + row * 32u * 17u;
            float acc = 0.0f;
            for (uint slot = 0u; slot < 10u; ++slot) {
                device const uchar* record = r0;
                if (slot == 1u) record = r1;
                else if (slot == 2u) record = r2;
                else if (slot == 3u) record = r3;
                else if (slot == 4u) record = r4;
                else if (slot == 5u) record = r5;
                else if (slot == 6u) record = r6;
                else if (slot == 7u) record = r7;
                else if (slot == 8u) record = r8;
                else if (slot == 9u) record = r9;
                const uint offset = base + block * 17u;
                const float scale = e8m0_scale(record[offset + 16u]);
                const uint xBase = slot * 1024u + block * 32u;
                float dot = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    const uchar b = record[offset + j];
                    dot = fma(
                        mxfp4_value(uint(b & 15u)) * scale,
                        x[xBase + j * 2u], dot);
                    dot = fma(
                        mxfp4_value(uint(b >> 4)) * scale,
                        x[xBase + j * 2u + 1u], dot);
                }
                acc = fma(weights[slot], dot, acc);
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) y[row] = acc;
        }
        """
}
