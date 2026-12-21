import Foundation
import Metal
import MetalPerformanceShaders

/// The vision tower's GPU path.
///
/// Dense GEMMs, per-head attention and softmax map to MetalPerformanceShaders
/// matrix kernels. Everything is float32, the same precision as the CPU oracle;
/// only the summation order inside a dot product differs, which the parity test
/// bounds. Weights are uploaded per call (one block at a time) so the 8 GB
/// nodes do not hold a 1.8 GB float copy of the 898 MB BF16 sidecar.
///
/// unchecked-invariant: `device` and `queue` are set once in `init` and never
/// reassigned; every buffer and command buffer is created per call.
package final class VisionMetal: @unchecked Sendable {
    package static let shared: VisionMetal? = VisionMetal()

    package let device: MTLDevice
    package let queue: MTLCommandQueue

    private init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return nil }
        self.device = device
        self.queue = queue
    }

    private func buffer(_ values: [Float]) -> MTLBuffer? {
        guard !values.isEmpty else { return nil }
        return values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            return device.makeBuffer(
                bytes: base, length: raw.count, options: .storageModeShared)
        }
    }

    private func matrix(_ buffer: MTLBuffer, rows: Int, columns: Int) -> MPSMatrix {
        MPSMatrix(
            buffer: buffer,
            descriptor: MPSMatrixDescriptor(
                rows: rows, columns: columns,
                rowBytes: columns * MemoryLayout<Float>.stride,
                dataType: .float32))
    }

    private func readback(_ buffer: MTLBuffer, count: Int) -> [Float] {
        var values = [Float](repeating: 0, count: count)
        values.withUnsafeMutableBytes { target in
            target.copyMemory(
                from: UnsafeRawBufferPointer(
                    start: buffer.contents(), count: count * MemoryLayout<Float>.stride))
        }
        return values
    }

    /// `y = x * weight^T + bias`, with `x` [rows, columns], `weight`
    /// [out, columns] and `bias` [out]. The weight buffer lives only for this
    /// call; the caller drops the Swift array with the tower block.
    package func linear(
        x: [Float], rows: Int, columns: Int,
        weight: [Float], out: Int, bias: [Float]
    ) -> [Float]? {
        // Metal objects are autoreleased; a command-line process has no run
        // loop to drain them, so one pool per call keeps a 27-block tower from
        // accumulating hundreds of completed command buffers and their
        // weight buffers.
        autoreleasepool {
            let bytes = MemoryLayout<Float>.stride
            guard
                let xb = buffer(x),
                let wb = buffer(weight),
                let yb = device.makeBuffer(
                    length: rows * out * bytes, options: .storageModeShared),
                let commandBuffer = queue.makeCommandBuffer()
            else { return nil }
            let multiplication = MPSMatrixMultiplication(
                device: device, transposeLeft: false, transposeRight: true,
                resultRows: rows, resultColumns: out, interiorColumns: columns,
                alpha: 1, beta: 0)
            multiplication.encode(
                commandBuffer: commandBuffer,
                leftMatrix: matrix(xb, rows: rows, columns: columns),
                rightMatrix: matrix(wb, rows: out, columns: columns),
                resultMatrix: matrix(yb, rows: rows, columns: out))
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            guard commandBuffer.status == .completed else { return nil }
            var y = readback(yb, count: rows * out)
            for row in 0..<rows {
                let base = row * out
                for index in 0..<out { y[base + index] += bias[index] }
            }
            return y
        }
    }

    /// One segment's attention: `softmax(q * k^T * scale) * v`, all on the GPU.
    /// `q`, `k` and `v` are [tokens, headDim] row-major. Video calls this once
    /// per frame, which is the reference's `cu_seqlens` split.
    package func attention(
        q: [Float], k: [Float], v: [Float],
        tokens: Int, headDim: Int, scale: Float
    ) -> [Float]? {
        autoreleasepool {
            let bytes = MemoryLayout<Float>.stride
            guard tokens > 0, tokens <= VisionTower.maximumTokens, headDim > 0,
                q.count == tokens * headDim, k.count == tokens * headDim,
                v.count == tokens * headDim
            else { return nil }
            guard let qb = buffer(q), let kb = buffer(k), let vb = buffer(v),
                let scores = device.makeBuffer(
                    length: tokens * tokens * bytes, options: .storageModeShared),
                let outBuffer = device.makeBuffer(
                    length: tokens * headDim * bytes, options: .storageModeShared),
                let commandBuffer = queue.makeCommandBuffer()
            else { return nil }

            let scoreMatrix = matrix(scores, rows: tokens, columns: tokens)
            let scoreProduct = MPSMatrixMultiplication(
                device: device, transposeLeft: false, transposeRight: true,
                resultRows: tokens, resultColumns: tokens, interiorColumns: headDim,
                alpha: Double(scale), beta: 0)
            scoreProduct.encode(
                commandBuffer: commandBuffer,
                leftMatrix: matrix(qb, rows: tokens, columns: headDim),
                rightMatrix: matrix(kb, rows: tokens, columns: headDim),
                resultMatrix: scoreMatrix)

            MPSMatrixSoftMax(device: device).encode(
                commandBuffer: commandBuffer,
                inputMatrix: scoreMatrix, resultMatrix: scoreMatrix)

            let valueProduct = MPSMatrixMultiplication(
                device: device, transposeLeft: false, transposeRight: false,
                resultRows: tokens, resultColumns: headDim, interiorColumns: tokens,
                alpha: 1, beta: 0)
            valueProduct.encode(
                commandBuffer: commandBuffer,
                leftMatrix: scoreMatrix,
                rightMatrix: matrix(vb, rows: tokens, columns: headDim),
                resultMatrix: matrix(outBuffer, rows: tokens, columns: headDim))
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            guard commandBuffer.status == .completed else { return nil }
            return readback(outBuffer, count: tokens * headDim)
        }
    }
}
