import Foundation
import Metal
import Core
import MetalBackend
import Runtime
import Transport
import TB4Net

public struct PipelineBenchmarkReport: Codable, Sendable {
    public let rank: UInt8
    public let rounds: Int
    public let streams: Int
    public let payloadBytes: Int
    public let shiftP50Microseconds: Double
    public let shiftP95Microseconds: Double
    public let totalSeconds: Double
    public let aggregateTokensPerSecond: Double
    public let perStreamTokensPerSecond: Double
    public let swapUsedBytes: UInt64
}

private enum PipelineBenchmarkError: Error, Equatable, Sendable {
    case invalidConfiguration(String)
    case missingWeights(String)
}

/// Plan V4 Stage 1: Physical 4-stage Pipeline Parallelism microbenchmark over TB4Net L2 (`pipelineShift`).
/// Measures 1-hop clockwise 20 KiB residual shifts (`rank -> (rank + 1) % 4`) with 4 concurrent
/// micro-batch streams across `node1`–`node4`.
public enum PipelineParallelBenchmark {
    public static func run(
        rank: Rank,
        rounds: Int = 200,
        warmup: Int = 20,
        streams: Int = 4,
        payloadBytes: Int = 20_480,
        timeoutSeconds: Int = 30
    ) throws -> PipelineBenchmarkReport {
        guard rounds > 0, warmup >= 0, streams > 0, payloadBytes > 0, timeoutSeconds > 0 else {
            throw PipelineBenchmarkError.invalidConfiguration(
                "rounds and payloadBytes must be positive; warmup must be >= 0 and timeout must be positive")
        }
        let digest = Digest.sha256(Data("TTDD-PlanV4-Pipeline-Benchmark-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let withCompute = ProcessInfo.processInfo.environment["TTDD_PIPELINE_COMPUTE"] == "1"
        let wholeMode = ProcessInfo.processInfo.environment["TTDD_PIPELINE_WHOLE"] == "1"
        let exactQ4Batch = Int(ProcessInfo.processInfo.environment["TTDD_PIPELINE_Q4_BATCH"] ?? "0") ?? 0
        let metalCtx: MetalContext? = (withCompute || wholeMode || exactQ4Batch > 0) ? try MetalContext() : nil
        let q3Store: ExpertQ3Store?
        let wholeReader: NVMeSliceReader?
        let slabBuf: MTLBuffer?
        let descBuf: MTLBuffer?
        let xBuf: MTLBuffer?
        let hiddenBuf: MTLBuffer?
        let outBuf: MTLBuffer?
        let channelCount = (wholeMode || exactQ4Batch > 0) ? 640 : 128
        let tileB = exactQ4Batch > 0 ? 36 : 28
        let slotStride = exactQ4Batch > 0 ? 2_768_896 : (wholeMode ? 2_162_688 : 655_360)
        let activeBits = exactQ4Batch > 0 ? 4 : 3
        let tokensPerTick = max(1, exactQ4Batch)
        let effectivePayloadBytes = payloadBytes * tokensPerTick
        if let ctx = metalCtx {
            if wholeMode {
                let stageURL = FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD/models/qwen38-v4-pp-q3/stage\(rank.rawValue)/stage_experts_q3.bin")
                wholeReader = try NVMeSliceReader(fileURL: stageURL, metalDevice: ctx.device)
                q3Store = nil
            } else if exactQ4Batch > 0 {
                let q4URL = FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid/node\(rank.rawValue + 1)/experts_l00_l11.bin")
                wholeReader = try NVMeSliceReader(fileURL: q4URL, metalDevice: ctx.device)
                q3Store = nil
            } else {
                let pkgRoot = FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid/node\(rank.rawValue + 1)", directoryHint: .isDirectory)
                guard let store = ExpertQ3Store(packageRoot: pkgRoot, metalDevice: ctx.device) else {
                    throw PipelineBenchmarkError.missingWeights(
                        "expert Q3 store not found at \(pkgRoot.path)")
                }
                q3Store = store
                wholeReader = nil
            }
            slabBuf = try ctx.makeSharedBuffer(byteCount: 12 * slotStride)
            let descriptors = try ctx.makeSharedBuffer(byteCount: 10 * MemoryLayout<FusedSliceDescriptor>.stride)
            descBuf = descriptors
            xBuf = try ctx.makeSharedBuffer(byteCount: 2560 * 4)
            hiddenBuf = try ctx.makeSharedBuffer(byteCount: 10 * channelCount * 4)
            outBuf = try ctx.makeSharedBuffer(byteCount: 2560 * 4)
            var descs: [FusedSliceDescriptor] = []
            for s in 0..<10 {
                let base = s * slotStride
                let gateUp = channelCount * 2 * (2560 / 64) * tileB
                descs.append(
                    FusedSliceDescriptor(
                        gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                        channelCount: UInt32(channelCount), hiddenOffset: UInt32(s * channelCount), routingWeight: 0.1
                    ))
            }
            descs.withUnsafeBytes { raw in
                UnsafeMutableRawBufferPointer(start: descriptors.contents(), count: descriptors.length)
                    .copyMemory(from: raw)
            }
        } else {
            q3Store = nil
            wholeReader = nil
            slabBuf = nil
            descBuf = nil
            xBuf = nil
            hiddenBuf = nil
            outBuf = nil
        }

        func runLocal12LayerStage(step: Int) throws {
            guard let ctx = metalCtx, let slab = slabBuf, let desc = descBuf,
                let x = xBuf, let h = hiddenBuf, let out = outBuf
            else {
                if metalCtx == nil { return }
                throw PipelineBenchmarkError.missingWeights(
                    "pipeline benchmark compute buffers or weights are unavailable")
            }
            for l in 0..<12 {
                if let wReader = wholeReader {
                    // ~1.5 misses/layer at 85% hit rate (exact Q4 or Q3 whole experts)
                    let missCount = (l % 2 == 0) ? 2 : 1
                    var reqs: [MetalBufferReadRequest] = []
                    for m in 0..<missCount {
                        let expIdx = (l * 512 + ((step * 31 + l * 13 + m * 7) % 512)) % 1024
                        reqs.append(
                            MetalBufferReadRequest(
                                fileOffset: expIdx * slotStride,
                                byteCount: slotStride,
                                bufferOffset: (m % 10) * slotStride
                            ))
                    }
                    try wReader.readIntoMetalBuffer(slab, requests: reqs)
                } else if let store = q3Store {
                    let missCount = (l % 4 == 0) ? 3 : 2
                    var reqs: [(entry: ExpertQ3Entry, bufferOffset: Int)] = []
                    for m in 0..<missCount {
                        let expID = UInt16((step * 31 + l * 13 + m * 7) % 512)
                        let layerID = UInt8(Int(rank.rawValue) * 12 + l)
                        guard let e = store.entry(layer: layerID, expert: expID) else {
                            throw PipelineBenchmarkError.missingWeights(
                                "missing expert \(expID) in layer \(layerID)")
                        }
                        reqs.append((entry: e, bufferOffset: (m % 10) * slotStride))
                    }
                    try store.loadBatch(into: slab, requests: reqs)
                }
                // Run `tokensPerTick` tokens in ONE single Metal CB (zero extra CB syncs!)
                try autoreleasepool {
                    guard let cb = ctx.commandQueue.makeCommandBuffer() else { return }
                    for _ in 0..<tokensPerTick {
                        try MetalOps.encodeFusedSlicedMoE(
                            context: ctx, commandBuffer: cb,
                            slab: slab, descriptors: desc,
                            numSlots: 10, maxChannelCount: channelCount,
                            x: x, hidden: h, outVec: out,
                            hiddenDim: 2560, expertBits: activeBits
                        )
                    }
                    cb.commit()
                    cb.waitUntilCompleted()
                }
            }
        }

        let sendBuf = [UInt8](repeating: rank.rawValue &+ 1, count: effectivePayloadBytes)
        var recvBuf = [UInt8](repeating: 0, count: effectivePayloadBytes)

        for step in 0..<warmup {
            try runLocal12LayerStage(step: step)
            try sendBuf.withUnsafeBytes { sRaw in
                try recvBuf.withUnsafeMutableBytes { rRaw in
                    guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                        throw TransportError.invalidElementCount(0)
                    }
                    try ring.pipelineShift(
                        send: sRawBase,
                        recv: rRawBase,
                        byteCount: effectivePayloadBytes,
                        layer: UInt8(step & 0xFF)
                    )
                }
            }
        }

        var shiftUs: [Double] = []
        shiftUs.reserveCapacity(rounds)
        let t0 = DispatchTime.now().uptimeNanoseconds
        for step in 0..<rounds {
            try runLocal12LayerStage(step: warmup + step)
            let s0 = DispatchTime.now().uptimeNanoseconds
            try sendBuf.withUnsafeBytes { sRaw in
                try recvBuf.withUnsafeMutableBytes { rRaw in
                    guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                        throw TransportError.invalidElementCount(0)
                    }
                    try ring.pipelineShift(
                        send: sRawBase,
                        recv: rRawBase,
                        byteCount: effectivePayloadBytes,
                        layer: UInt8(step & 0xFF)
                    )
                }
            }
            let s1 = DispatchTime.now().uptimeNanoseconds
            shiftUs.append(Double(s1 - s0) / 1_000.0)
        }
        let t1 = DispatchTime.now().uptimeNanoseconds
        let totalSec = Double(t1 - t0) / 1_000_000_000.0
        shiftUs.sort()
        let p50 = shiftUs[shiftUs.count / 2]
        let p95 = shiftUs[min(shiftUs.count - 1, Int(Double(shiftUs.count) * 0.95))]
        let swap = try SessionState.swapObservation().usedBytes

        let aggTokPerSec = totalSec > 0 ? Double(rounds * tokensPerTick) / totalSec : 0
        let perStreamTokPerSec = aggTokPerSec / Double(max(1, streams * tokensPerTick))

        return PipelineBenchmarkReport(
            rank: rank.rawValue,
            rounds: rounds,
            streams: streams,
            payloadBytes: payloadBytes,
            shiftP50Microseconds: p50,
            shiftP95Microseconds: p95,
            totalSeconds: totalSec,
            aggregateTokensPerSecond: aggTokPerSec,
            perStreamTokensPerSecond: perStreamTokPerSec,
            swapUsedBytes: swap
        )
    }
}
