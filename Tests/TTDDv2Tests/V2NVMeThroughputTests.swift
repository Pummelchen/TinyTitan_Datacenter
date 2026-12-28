import Darwin
import Foundation
import Metal
import MetalBackendV2
import TTDDv2
import XCTest

final class V2NVMeThroughputTests: XCTestCase {
    func testTwoReaderFNOCACHE544KiBThroughputIsolatedAndUnder50GBsGPULoad() throws {
        // Resolve local node's `experts_tail_v2.bin` (`node1`..`node4`)
        let v2Root = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-v2")
        var tailURL: URL? = nil
        var nodeLabel = "unknown"
        for r in 0..<4 {
            let candidate = v2Root.appendingPathComponent("node\(r + 1)/experts_tail_v2.bin")
            if FileManager.default.fileExists(atPath: candidate.path) {
                tailURL = candidate
                nodeLabel = "node\(r + 1)"
                break
            }
        }
        guard let tailURL else {
            throw XCTSkip("experts_tail_v2.bin not yet packed under ~/Downloads/TTDD/models/mistral5nano-v2")
        }

        let totalSlicesInFile = V2Constants.totalTargetExperts // 14,336
        let totalBenchmarkSlices = 4_096 // 4,096 * 544 KiB = 2.125 GiB
        let windowSize = 32
        let sliceBytes = Hobbit2D32Layout.sliceBytes // 557,056 B

        // Deterministic permutation of 4,096 unique slice indices across 0..<14,336
        var allIndices = Array(0..<totalSlicesInFile)
        var rng: UInt64 = 0x9E37_79B9_7F4A_7C15
        for i in stride(from: allIndices.count - 1, through: 1, by: -1) {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let j = Int((rng >> 33) % UInt64(i + 1))
            allIndices.swapAt(i, j)
        }
        let chosen = Array(allIndices.prefix(totalBenchmarkSlices))

        let reader = try V2NVMeReader(fileURL: tailURL, bounceWindowSlices: windowSize)

        func runWindows() throws -> (gibPerSec: Double, slicesPerSec: Double, p50WindowMs: Double) {
            var windowLatenciesMs: [Double] = []
            windowLatenciesMs.reserveCapacity(totalBenchmarkSlices / windowSize)
            let tStart = DispatchTime.now().uptimeNanoseconds

            var cursor = 0
            while cursor < totalBenchmarkSlices {
                let count = min(windowSize, totalBenchmarkSlices - cursor)
                var reqs: [V2NVMeReader.ReadRequest] = []
                reqs.reserveCapacity(count)
                for k in 0..<count {
                    let sliceIdx = chosen[cursor + k]
                    let fileOff = UInt64(sliceIdx) * UInt64(sliceBytes)
                    let dst = ((k & 1) == 0 ? reader.bounceBuffer0 : reader.bounceBuffer1)
                        .advanced(by: (k / 2) * sliceBytes)
                    reqs.append(V2NVMeReader.ReadRequest(fileOffset: fileOff, destination: dst, byteCount: sliceBytes))
                }
                let w0 = DispatchTime.now().uptimeNanoseconds
                try reader.readBatchLBASorted(reqs)
                let w1 = DispatchTime.now().uptimeNanoseconds
                windowLatenciesMs.append(Double(w1 - w0) / 1_000_000.0)
                cursor += count
            }

            let tEnd = DispatchTime.now().uptimeNanoseconds
            let secs = Double(tEnd - tStart) / 1_000_000_000.0
            let totalBytes = Double(totalBenchmarkSlices) * Double(sliceBytes)
            let gibPerSec = (totalBytes / (1024.0 * 1024.0 * 1024.0)) / secs
            let slicesPerSec = Double(totalBenchmarkSlices) / secs
            let sortedMs = windowLatenciesMs.sorted()
            let p50PerSliceMs = (sortedMs[sortedMs.count / 2]) / Double(windowSize)
            return (gibPerSec, slicesPerSec, p50PerSliceMs)
        }

        // 1. Isolated 2-reader F_NOCACHE benchmark
        let isolated = try runWindows()

        // 2. Concurrent benchmark under ~50 GB/s Metal DRAM copy load (`32 MiB -> 32 MiB`)
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            XCTFail("Metal device unavailable")
            return
        }
        let shaderLib = try V2ShaderLibrary(device: device)
        guard let fn = shaderLib.library.makeFunction(name: "v2_copy_bandwidth_probe") else {
            XCTFail("missing v2_copy_bandwidth_probe")
            return
        }
        let pso = try device.makeComputePipelineState(function: fn)
        let copyBytes = 32 * 1024 * 1024
        guard let srcBuf = device.makeBuffer(length: copyBytes, options: .storageModeShared),
              let dstBuf = device.makeBuffer(length: copyBytes, options: .storageModeShared)
        else {
            XCTFail("failed to allocate 32 MiB GPU bandwidth probe buffers")
            return
        }
        memset(srcBuf.contents(), 0x5A, copyBytes)
        memset(dstBuf.contents(), 0, copyBytes)

        final class GPUPressureHarness: @unchecked Sendable {
            let queue: MTLCommandQueue
            let pso: MTLComputePipelineState
            let srcBuf: MTLBuffer
            let dstBuf: MTLBuffer
            let countVec4: UInt32
            private let lock = NSLock()
            private var stopped = false

            init(
                queue: MTLCommandQueue,
                pso: MTLComputePipelineState,
                srcBuf: MTLBuffer,
                dstBuf: MTLBuffer,
                countVec4: UInt32
            ) {
                self.queue = queue
                self.pso = pso
                self.srcBuf = srcBuf
                self.dstBuf = dstBuf
                self.countVec4 = countVec4
            }

            func stop() { lock.lock(); stopped = true; lock.unlock() }
            var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }

            func runLoop() {
                var cv = countVec4
                let tg = MTLSize(width: 256, height: 1, depth: 1)
                let grid = MTLSize(width: (Int(cv) + 255) / 256, height: 1, depth: 1)
                while !isStopped {
                    guard let cb = queue.makeCommandBuffer(),
                          let enc = cb.makeComputeCommandEncoder()
                    else { break }
                    enc.setComputePipelineState(pso)
                    enc.setBuffer(srcBuf, offset: 0, index: 0)
                    enc.setBuffer(dstBuf, offset: 0, index: 1)
                    enc.setBytes(&cv, length: 4, index: 2)
                    for _ in 0..<8 {
                        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                    }
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                }
            }
        }
        let harness = GPUPressureHarness(
            queue: queue,
            pso: pso,
            srcBuf: srcBuf,
            dstBuf: dstBuf,
            countVec4: UInt32(copyBytes / 16)
        )
        let gpuDone = DispatchSemaphore(value: 0)

        DispatchQueue.global(qos: .userInitiated).async {
            harness.runLoop()
            gpuDone.signal()
        }

        let concurrent = try runWindows()
        harness.stop()
        gpuDone.wait()

        V2Trace.emit([
            "task": "V2-M0.3",
            "node": nodeLabel,
            "slices": totalBenchmarkSlices,
            "window": windowSize,
            "isolated_gib_s": Double(String(format: "%.3f", isolated.gibPerSec)) ?? isolated.gibPerSec,
            "isolated_slices_s": Double(String(format: "%.1f", isolated.slicesPerSec)) ?? isolated.slicesPerSec,
            "isolated_p50_ms": Double(String(format: "%.3f", isolated.p50WindowMs)) ?? isolated.p50WindowMs,
            "concurrent_gib_s": Double(String(format: "%.3f", concurrent.gibPerSec)) ?? concurrent.gibPerSec,
            "concurrent_slices_s": Double(String(format: "%.1f", concurrent.slicesPerSec)) ?? concurrent.slicesPerSec,
            "concurrent_p50_ms": Double(String(format: "%.3f", concurrent.p50WindowMs)) ?? concurrent.p50WindowMs
        ])

        XCTAssertGreaterThanOrEqual(isolated.gibPerSec, 1.48, "isolated NVMe GiB/s below 1.48 gate on \(nodeLabel)")
        XCTAssertGreaterThanOrEqual(concurrent.gibPerSec, 1.18, "concurrent GPU-loaded NVMe GiB/s below 1.18 gate on \(nodeLabel)")
    }
}
