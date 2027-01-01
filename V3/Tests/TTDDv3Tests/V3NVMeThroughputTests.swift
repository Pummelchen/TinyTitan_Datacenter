import Darwin
import Foundation
import Metal
import MetalBackendV2
import TTDDv3
import XCTest

final class V2NVMeThroughputTests: XCTestCase {
    private struct BenchmarkResult {
        let gibPerSec: Double
        let slicesPerSec: Double
        let p50SliceMs: Double
    }

    func testTwoReaderFNOCACHE544KiBThroughputIsolatedAndUnder50GBsGPULoad() throws {
        guard let artifact = Self.localTailArtifact() else {
            throw XCTSkip("local experts_tail_v2.bin is not packed yet; V2-M0.3 hardware gate is PENDING")
        }
        let tailURL = artifact.url
        let nodeLabel = artifact.node
        let totalSlicesInFile = V2Constants.totalTargetExperts
        let totalBenchmarkSlices = 4_096
        let windowSize = 32
        let sliceBytes = Hobbit2D32Layout.sliceBytes
        let expectedFileBytes = UInt64(totalSlicesInFile * sliceBytes)
        let attrs = try FileManager.default.attributesOfItem(atPath: tailURL.path)
        guard let fileSize = attrs[.size] as? NSNumber,
              fileSize.uint64Value == expectedFileBytes
        else {
            XCTFail("invalid experts_tail_v2.bin size on \(nodeLabel); expected \(expectedFileBytes)")
            return
        }

        // Deterministic permutation of 4,096 unique slice indices across 0..<14,336.
        var allIndices = Array(0..<totalSlicesInFile)
        var rng: UInt64 = 0x9E37_79B9_7F4A_7C15
        for i in stride(from: allIndices.count - 1, through: 1, by: -1) {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let j = Int((rng >> 33) % UInt64(i + 1))
            allIndices.swapAt(i, j)
        }
        let chosen = Array(allIndices.prefix(totalBenchmarkSlices))
        let reader = try V2NVMeReader(fileURL: tailURL, bounceWindowSlices: windowSize)

        func runWindows() throws -> BenchmarkResult {
            var sliceLatenciesMs: [Double] = []
            sliceLatenciesMs.reserveCapacity(totalBenchmarkSlices)
            let start = V2Trace.continuousTimeMicroseconds()

            for windowStart in stride(from: 0, to: totalBenchmarkSlices, by: windowSize) {
                let count = min(windowSize, totalBenchmarkSlices - windowStart)
                // Sort before assigning destinations as well as inside the reader.  Even sorted
                // positions use bounceBuffer0 and odd positions use bounceBuffer1, so the two
                // pthread workers never write the same bounce slot.
                let planned = chosen[windowStart..<(windowStart + count)].map { sliceIndex in
                    (sliceIndex: sliceIndex, offset: UInt64(sliceIndex) * UInt64(sliceBytes))
                }.sorted { lhs, rhs in
                    if lhs.offset != rhs.offset { return lhs.offset < rhs.offset }
                    return lhs.sliceIndex < rhs.sliceIndex
                }
                var requests: [V2NVMeReader.ReadRequest] = []
                requests.reserveCapacity(count)
                for (sortedPosition, item) in planned.enumerated() {
                    let buffer = (sortedPosition & 1) == 0 ? reader.bounceBuffer0! : reader.bounceBuffer1!
                    let destination = buffer.advanced(by: (sortedPosition / 2) * sliceBytes)
                    requests.append(
                        V2NVMeReader.ReadRequest(
                            fileOffset: item.offset,
                            destination: destination,
                            byteCount: sliceBytes
                        )
                    )
                }
                let timings = try reader.readBatchLBASorted(requests)
                guard timings.count == count else {
                    throw V2NVMeReader.ReaderError.invalidBatch("missing per-read timing results")
                }
                sliceLatenciesMs.append(contentsOf: timings.map { $0.latencyMicroseconds / 1_000.0 })
            }

            let elapsedSeconds = V2Trace.elapsedMicroseconds(since: start) / 1_000_000.0
            guard elapsedSeconds > 0 else {
                throw V2NVMeReader.ReaderError.invalidBatch("non-positive benchmark duration")
            }
            let totalBytes = Double(totalBenchmarkSlices) * Double(sliceBytes)
            return BenchmarkResult(
                gibPerSec: (totalBytes / (1024.0 * 1024.0 * 1024.0)) / elapsedSeconds,
                slicesPerSec: Double(totalBenchmarkSlices) / elapsedSeconds,
                p50SliceMs: Self.median(sliceLatenciesMs)
            )
        }

        // 1. Isolated 2-reader F_NOCACHE benchmark.
        let isolated = try runWindows()

        // 2. Concurrent benchmark under the looping Metal 32 MiB -> 32 MiB copy probe.
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable; concurrent V2-M0.3 gate is PENDING")
        }
        let shaderLib = try V2ShaderLibrary(device: device)
        guard let function = shaderLib.library.makeFunction(name: "v2_copy_bandwidth_probe") else {
            XCTFail("missing v2_copy_bandwidth_probe")
            return
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        let copyBytes = 32 * 1024 * 1024
        guard let sourceBuffer = device.makeBuffer(length: copyBytes, options: .storageModeShared),
              let destinationBuffer = device.makeBuffer(length: copyBytes, options: .storageModeShared)
        else {
            XCTFail("failed to allocate 32 MiB GPU bandwidth probe buffers")
            return
        }
        memset(sourceBuffer.contents(), 0x5A, copyBytes)
        memset(destinationBuffer.contents(), 0, copyBytes)

        final class GPUPressureHarness: @unchecked Sendable {
            let queue: MTLCommandQueue
            let pipeline: MTLComputePipelineState
            let sourceBuffer: MTLBuffer
            let destinationBuffer: MTLBuffer
            let countVec4: UInt32
            private let lock = NSLock()
            private var stopped = false
            private var failed = false
            private var commandBuffers = 0
            private var gpuSeconds = 0.0

            init(
                queue: MTLCommandQueue,
                pipeline: MTLComputePipelineState,
                sourceBuffer: MTLBuffer,
                destinationBuffer: MTLBuffer,
                countVec4: UInt32
            ) {
                self.queue = queue
                self.pipeline = pipeline
                self.sourceBuffer = sourceBuffer
                self.destinationBuffer = destinationBuffer
                self.countVec4 = countVec4
            }

            func stop() {
                lock.lock()
                stopped = true
                lock.unlock()
            }

            var isStopped: Bool {
                lock.lock()
                defer { lock.unlock() }
                return stopped
            }

            func runLoop() {
                var count = countVec4
                let threadgroup = MTLSize(width: 256, height: 1, depth: 1)
                let grid = MTLSize(width: (Int(count) + 255) / 256, height: 1, depth: 1)
                while !isStopped {
                    guard let commandBuffer = queue.makeCommandBuffer(),
                          let encoder = commandBuffer.makeComputeCommandEncoder()
                    else {
                        lock.lock(); failed = true; stopped = true; lock.unlock()
                        break
                    }
                    encoder.setComputePipelineState(pipeline)
                    encoder.setBuffer(sourceBuffer, offset: 0, index: 0)
                    encoder.setBuffer(destinationBuffer, offset: 0, index: 1)
                    encoder.setBytes(&count, length: 4, index: 2)
                    for _ in 0..<8 {
                        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: threadgroup)
                    }
                    encoder.endEncoding()
                    commandBuffer.commit()
                    commandBuffer.waitUntilCompleted()
                    lock.lock()
                    commandBuffers += 1
                    gpuSeconds += max(0.0, commandBuffer.gpuEndTime - commandBuffer.gpuStartTime)
                    if commandBuffer.status != .completed { failed = true }
                    lock.unlock()
                }
            }

            func snapshot() -> (failed: Bool, commandBuffers: Int, gpuSeconds: Double) {
                lock.lock()
                defer { lock.unlock() }
                return (failed, commandBuffers, gpuSeconds)
            }
        }

        let pressure = GPUPressureHarness(
            queue: queue,
            pipeline: pipeline,
            sourceBuffer: sourceBuffer,
            destinationBuffer: destinationBuffer,
            countVec4: UInt32(copyBytes / 16)
        )
        let gpuDone = DispatchSemaphore(value: 0)
        var gpuStopped = false
        defer {
            if !gpuStopped {
                pressure.stop()
                gpuDone.wait()
            }
        }
        DispatchQueue.global(qos: .userInitiated).async {
            pressure.runLoop()
            gpuDone.signal()
        }

        let concurrent = try runWindows()
        pressure.stop()
        gpuDone.wait()
        gpuStopped = true
        let pressureSnapshot = pressure.snapshot()
        guard !pressureSnapshot.failed, pressureSnapshot.commandBuffers > 0,
              pressureSnapshot.gpuSeconds > 0
        else {
            XCTFail("GPU pressure probe did not complete a measurable copy load")
            return
        }
        // Each command buffer dispatches eight 32 MiB copies; count both source read and destination write.
        let pressureBytes = Double(pressureSnapshot.commandBuffers) * 8.0 * Double(copyBytes) * 2.0
        let pressureGiBPerSec = (pressureBytes / (1024.0 * 1024.0 * 1024.0)) / pressureSnapshot.gpuSeconds

        V2Trace.emit([
            "task": "V2-M0.3",
            "node": nodeLabel,
            "slices": totalBenchmarkSlices,
            "window": windowSize,
            "isolated_gib_s": isolated.gibPerSec,
            "isolated_slices_s": isolated.slicesPerSec,
            "isolated_p50_ms": isolated.p50SliceMs,
            "concurrent_gib_s": concurrent.gibPerSec,
            "concurrent_slices_s": concurrent.slicesPerSec,
            "concurrent_p50_ms": concurrent.p50SliceMs,
            "gpu_pressure_gib_s": pressureGiBPerSec,
            "gpu_command_buffers": pressureSnapshot.commandBuffers
        ])

        XCTAssertGreaterThanOrEqual(isolated.gibPerSec, 1.48, "isolated NVMe GiB/s below 1.48 gate on \(nodeLabel)")
        XCTAssertGreaterThanOrEqual(isolated.slicesPerSec, 2_800, "isolated slices/s below 2,800 gate")
        XCTAssertLessThanOrEqual(isolated.p50SliceMs, 0.66, "isolated p50 slice latency above 0.66 ms")
        XCTAssertGreaterThanOrEqual(concurrent.gibPerSec, 1.18, "concurrent NVMe GiB/s below 1.18 gate")
        XCTAssertGreaterThanOrEqual(concurrent.slicesPerSec, 2_220, "concurrent slices/s below 2,220 gate")
    }

    func testTwoReaderBatchValidationTimingsAndDataIntegrity() throws {
        let root = URL(
            fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/.v2-nvme-unit-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let fileURL = root.appendingPathComponent("slices.bin")
        let recordBytes = 1_024
        var source = [UInt8](repeating: 0, count: 4 * recordBytes)
        for index in source.indices {
            source[index] = UInt8((index / recordBytes * 37 + index % 251) & 0xFF)
        }
        try Data(source).write(to: fileURL)

        XCTAssertThrowsError(try V2NVMeReader(fileURL: fileURL, bounceWindowSlices: 1))
        let reader = try V2NVMeReader(fileURL: fileURL, bounceWindowSlices: 4)
        var destination = [UInt8](repeating: 0, count: source.count)
        try destination.withUnsafeMutableBytes { raw in
            // Deliberately submit offsets out of order.  Each request keeps its own destination,
            // while the reader sorts the execution order and returns sorted-batch timings.
            let offsets = [3, 0, 2, 1]
            let requests = offsets.enumerated().map { index, record in
                V2NVMeReader.ReadRequest(
                    fileOffset: UInt64(record * recordBytes),
                    destination: raw.baseAddress!.advanced(by: index * recordBytes),
                    byteCount: recordBytes
                )
            }
            let timings = try reader.readBatchLBASorted(requests)
            XCTAssertEqual(timings.map(\.requestIndex), [0, 1, 2, 3])
            XCTAssertEqual(timings.map(\.fileOffset), [0, 1_024, 2_048, 3_072].map { UInt64($0) })
            XCTAssertTrue(timings.allSatisfy { $0.bytesRead == recordBytes && $0.latencyMicroseconds >= 0 })

            XCTAssertThrowsError(
                try reader.readBatchLBASorted(Array(requests) + [requests[0]])
            )
        }
        for (destinationRecord, sourceRecord) in [3, 0, 2, 1].enumerated() {
            let destinationStart = destinationRecord * recordBytes
            let sourceStart = sourceRecord * recordBytes
            for offset in 0..<recordBytes {
                XCTAssertEqual(
                    destination[destinationStart + offset],
                    source[sourceStart + offset],
                    "data mismatch at destination record \(destinationRecord), byte \(offset)"
                )
            }
        }
    }

    private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let ordered = values.sorted()
        let middle = ordered.count / 2
        if ordered.count % 2 == 0 {
            return (ordered[middle - 1] + ordered[middle]) / 2.0
        }
        return ordered[middle]
    }

    private static func localTailArtifact() -> (url: URL, node: String)? {
        let root = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-v2")
        let host = ProcessInfo.processInfo.hostName.lowercased()
        var localRank: Int?
        for rank in 0..<4 {
            let node = "node\(rank + 1)"
            if host == node || host.hasPrefix(node + ".") || host.hasPrefix(node + "-") {
                localRank = rank
                break
            }
        }
        if localRank == nil {
            let existing = (0..<4).filter {
                FileManager.default.fileExists(
                    atPath: root.appendingPathComponent("node\($0 + 1)/experts_tail_v2.bin").path
                )
            }
            guard existing.count == 1 else { return nil }
            localRank = existing[0]
        }
        guard let localRank else { return nil }
        let node = "node\(localRank + 1)"
        let url = root.appendingPathComponent(node).appendingPathComponent("experts_tail_v2.bin")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        return (url, node)
    }
}
