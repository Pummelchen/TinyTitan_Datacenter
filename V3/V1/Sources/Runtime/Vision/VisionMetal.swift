import Foundation
import Metal
import MetalPerformanceShaders

/// The vision tower's GPU path.
///
/// Dense GEMMs, per-head attention and softmax map to MetalPerformanceShaders
/// matrix kernels. Everything is float32, the same precision as the CPU oracle;
/// only the summation order inside a dot product differs, which the parity test
/// bounds.
///
/// Zero-churn 8 GB node invariant (`NEW-C1-27`):
/// `VisionMetal` reuses one lock-protected set of `.storageModeShared` scratch
/// `MTLBuffer`s (`scratchX`, `scratchW`, `scratchY`) across all 276 GEMM /
/// attention calls in a vision forward pass instead of calling `device.makeBuffer`
/// 276 times per image (~50 MiB/call × 276 = ~5.2 GiB of transient `IOGPU` kernel
/// pool churn, which pushed rank 0 into swapouts when 4.14 GiB of wired LLM slabs
/// were resident).
package final class VisionMetal: @unchecked Sendable {
    package static let shared: VisionMetal? = VisionMetal()

    package let device: MTLDevice
    package let queue: MTLCommandQueue
    private let scratchLock = NSLock()
    private var scratchX: MTLBuffer?
    private var scratchW: MTLBuffer?
    private var scratchY: MTLBuffer?

    private init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return nil }
        self.device = device
        self.queue = queue
    }

    private func ensureScratch(slot: inout MTLBuffer?, byteCount: Int) -> MTLBuffer? {
        guard byteCount > 0 else { return nil }
        if let existing = slot, existing.length >= byteCount {
            return existing
        }
        let aligned = (byteCount + 16_383) & ~16_383
        slot = nil
        guard let created = device.makeBuffer(length: aligned, options: .storageModeShared) else {
            return nil
        }
        slot = created
        return created
    }

    /// Releases pooled scratch `MTLBuffer`s after an image/PDF/video encode finishes so idle
    /// `IOGPU` footprint returns immediately to baseline (`0` retained vision `IOGPU` bytes).
    package func releaseScratchBuffers() {
        scratchLock.lock()
        scratchX = nil
        scratchW = nil
        scratchY = nil
        scratchLock.unlock()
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
    /// [out, columns] and `bias` [out], reading `weight` directly from an unsafe pointer.
    package func linearPointer(
        x: [Float], rows: Int, columns: Int,
        weightPtr: UnsafePointer<Float>, weightCount: Int,
        out: Int, bias: [Float]?
    ) -> [Float]? {
        guard rows > 0, columns > 0, out > 0,
            x.count == rows * columns,
            weightCount == out * columns
        else { return nil }
        scratchLock.lock()
        defer { scratchLock.unlock() }
        return autoreleasepool {
            let bytes = MemoryLayout<Float>.stride
            let xBytes = x.count * bytes
            let wBytes = weightCount * bytes
            let yBytes = rows * out * bytes
            guard
                let xb = ensureScratch(slot: &scratchX, byteCount: xBytes),
                let wb = ensureScratch(slot: &scratchW, byteCount: wBytes),
                let yb = ensureScratch(slot: &scratchY, byteCount: yBytes),
                let commandBuffer = queue.makeCommandBuffer()
            else { return nil }
            x.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(xb.contents(), base, xBytes)
                }
            }
            memcpy(wb.contents(), weightPtr, wBytes)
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
            if let bias, bias.count == out {
                for row in 0..<rows {
                    let base = row * out
                    for index in 0..<out { y[base + index] += bias[index] }
                }
            }
            return y
        }
    }

    /// `y = x * weight^T + bias`, with `x` [rows, columns], `weight`
    /// [out, columns] and `bias` [out].
    package func linear(
        x: [Float], rows: Int, columns: Int,
        weight: [Float], out: Int, bias: [Float]
    ) -> [Float]? {
        weight.withUnsafeBufferPointer { wp in
            guard let base = wp.baseAddress else { return nil }
            return linearPointer(
                x: x, rows: rows, columns: columns,
                weightPtr: base, weightCount: wp.count,
                out: out, bias: bias)
        }
    }

    /// One segment's attention: `softmax(q * k^T * scale) * v`, all on the GPU.
    /// `q`, `k` and `v` are [tokens, headDim] row-major. Video calls this once
    /// per frame, which is the reference's `cu_seqlens` split.
    package func attention(
        q: [Float], k: [Float], v: [Float],
        tokens: Int, headDim: Int, scale: Float
    ) -> [Float]? {
        scratchLock.lock()
        defer { scratchLock.unlock() }
        return autoreleasepool {
            let bytes = MemoryLayout<Float>.stride
            guard tokens > 0, tokens <= VisionTower.maximumTokens, headDim > 0,
                q.count == tokens * headDim, k.count == tokens * headDim,
                v.count == tokens * headDim
            else { return nil }
            let qkvElemBytes = tokens * headDim * bytes
            let packedQKVBytes = 3 * qkvElemBytes
            let scoreBytes = tokens * tokens * bytes
            guard
                let qkvBuf = ensureScratch(slot: &scratchX, byteCount: packedQKVBytes),
                let scores = ensureScratch(slot: &scratchW, byteCount: scoreBytes),
                let outBuffer = ensureScratch(slot: &scratchY, byteCount: qkvElemBytes),
                let commandBuffer = queue.makeCommandBuffer()
            else { return nil }
            q.withUnsafeBytes { if let b = $0.baseAddress { memcpy(qkvBuf.contents(), b, qkvElemBytes) } }
            k.withUnsafeBytes { if let b = $0.baseAddress { memcpy(qkvBuf.contents().advanced(by: qkvElemBytes), b, qkvElemBytes) } }
            v.withUnsafeBytes { if let b = $0.baseAddress { memcpy(qkvBuf.contents().advanced(by: 2 * qkvElemBytes), b, qkvElemBytes) } }

            let rowBytes = headDim * bytes
            let qDesc = MPSMatrixDescriptor(rows: tokens, columns: headDim, rowBytes: rowBytes, dataType: .float32)
            let qMat = MPSMatrix(buffer: qkvBuf, offset: 0, descriptor: qDesc)
            let kMat = MPSMatrix(buffer: qkvBuf, offset: qkvElemBytes, descriptor: qDesc)
            let vMat = MPSMatrix(buffer: qkvBuf, offset: 2 * qkvElemBytes, descriptor: qDesc)
            let scoreMatrix = matrix(scores, rows: tokens, columns: tokens)
            let scoreProduct = MPSMatrixMultiplication(
                device: device, transposeLeft: false, transposeRight: true,
                resultRows: tokens, resultColumns: tokens, interiorColumns: headDim,
                alpha: Double(scale), beta: 0)
            scoreProduct.encode(
                commandBuffer: commandBuffer,
                leftMatrix: qMat,
                rightMatrix: kMat,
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
                rightMatrix: vMat,
                resultMatrix: matrix(outBuffer, rows: tokens, columns: headDim))
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            guard commandBuffer.status == .completed else { return nil }
            return readback(outBuffer, count: tokens * headDim)
        }
    }
}
