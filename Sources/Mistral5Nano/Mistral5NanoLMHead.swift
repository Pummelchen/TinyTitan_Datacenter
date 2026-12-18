import Accelerate
import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoLMHeadWeights: Sendable {
    public let weightBF16: Data
    public let localStart: Int
    public let localRows: Int

    public init(weightBF16: Data, localStart: Int, localRows: Int) {
        self.weightBF16 = weightBF16
        self.localStart = localStart
        self.localRows = localRows
    }
}

/// Local vocabulary-slice logits. A full vocabulary requires gathering the
/// local slices from all ranks.
public final class Mistral5NanoLMHead {
    private let linear: Mistral5NanoBF16LinearKernel
    private let cpuLock = NSLock()
    private var cpuWeights: [Float]?
    private var cpuRowStart = 0
    private var cpuRowCount = 0
    private let cpuWorkers = 8

    public init(context: MetalContext? = nil) throws {
        self.linear = try Mistral5NanoBF16LinearKernel(context: context)
    }

    /// Preconverts the suffix rows used by CPU-assisted GEMV.
    public func prepareCPULogits(
        weights: Mistral5NanoLMHeadWeights, cpuRows: Int
    ) {
        let rows = max(0, min(cpuRows, weights.localRows))
        guard rows > 0 else { return }
        let start = weights.localRows - rows
        let columns = Mistral5NanoModelGeometry.hiddenSize
        var converted = [Float](repeating: 0, count: rows * columns)
        weights.weightBF16.withUnsafeBytes { raw in
            let bits = raw.bindMemory(to: UInt16.self)
            converted.withUnsafeMutableBufferPointer { out in
                DispatchQueue.concurrentPerform(iterations: cpuWorkers) { worker in
                    let workerRows = (rows + cpuWorkers - 1) / cpuWorkers
                    let rowStart = worker * workerRows
                    let rowEnd = min(rows, rowStart + workerRows)
                    guard rowStart < rowEnd else { return }
                    for row in rowStart..<rowEnd {
                        let source = (start + row) * columns
                        let destination = row * columns
                        for col in 0..<columns {
                            out[destination + col] = Float(
                                bitPattern: UInt32(bits[source + col]) << 16)
                        }
                    }
                }
            }
        }
        cpuLock.lock()
        cpuWeights = converted
        cpuRowStart = start
        cpuRowCount = rows
        cpuLock.unlock()
    }

    public var cpuRowCountPrepared: Int {
        cpuLock.lock(); defer { cpuLock.unlock() }
        return cpuRowCount
    }

    public func cpuLogits(hidden: [Float]) -> [Float] {
        let columns = Mistral5NanoModelGeometry.hiddenSize
        cpuLock.lock()
        let weights = cpuWeights
        let rows = cpuRowCount
        cpuLock.unlock()
        guard let weights, rows > 0, hidden.count == columns else { return [] }
        var result = [Float](repeating: 0, count: rows)
        hidden.withUnsafeBufferPointer { x in
            weights.withUnsafeBufferPointer { w in
                result.withUnsafeMutableBufferPointer { out in
                    guard let xBase = x.baseAddress, let wBase = w.baseAddress,
                        let outBase = out.baseAddress
                    else { return }
                    DispatchQueue.concurrentPerform(iterations: cpuWorkers) { worker in
                        let workerRows = (rows + cpuWorkers - 1) / cpuWorkers
                        let rowStart = worker * workerRows
                        let rowEnd = min(rows, rowStart + workerRows)
                        guard rowStart < rowEnd else { return }
                        for row in rowStart..<rowEnd {
                            var dot: Float = 0
                            vDSP_dotpr(
                                wBase + row * columns, 1, xBase, 1,
                                &dot, vDSP_Length(columns))
                            outBase[row] = dot
                        }
                    }
                }
            }
        }
        return result
    }

    public func localLogits(
        hidden: [Float], weights: Mistral5NanoLMHeadWeights
    ) throws -> [Float] {
        guard hidden.count == Mistral5NanoModelGeometry.hiddenSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "LM head hidden input must have 3072 elements")
        }
        return try linear.gemv(
            weights: weights.weightBF16, input: hidden,
            rows: weights.localRows, columns: Mistral5NanoModelGeometry.hiddenSize)
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        try linear.makeCommandBuffer()
    }

    public func encodeLocalLogits(
        hiddenBuffer: MTLBuffer, weights: Mistral5NanoLMHeadWeights,
        command: MTLCommandBuffer, rowCount: Int? = nil
    ) throws -> MTLBuffer {
        let gpuRows = rowCount ?? weights.localRows
        guard gpuRows > 0, gpuRows <= weights.localRows,
            hiddenBuffer.length
                >= Mistral5NanoModelGeometry.hiddenSize
                    * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid LM head encode inputs")
        }
        let prefixBytes = gpuRows
            * Mistral5NanoModelGeometry.hiddenSize
            * MemoryLayout<UInt16>.stride
        guard weights.weightBF16.count >= prefixBytes else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "LM head weight prefix is out of range")
        }
        let prefixWeights = weights.weightBF16[..<prefixBytes]
        let output = try linear.makeSharedBuffer(
            length: gpuRows * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: prefixWeights, inputBuffer: hiddenBuffer,
            outputBuffer: output, rows: gpuRows,
            columns: Mistral5NanoModelGeometry.hiddenSize,
            command: command)
        return output
    }
}
