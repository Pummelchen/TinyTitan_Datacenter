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
        let digest = Digest.sha256(Data("TTDD-PlanV4-Pipeline-Benchmark-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let sendBuf = [UInt8](repeating: rank.rawValue &+ 1, count: payloadBytes)
        var recvBuf = [UInt8](repeating: 0, count: payloadBytes)

        for step in 0..<warmup {
            try sendBuf.withUnsafeBytes { sRaw in
                try recvBuf.withUnsafeMutableBytes { rRaw in
                    try ring.pipelineShift(
                        send: sRaw.baseAddress!,
                        recv: rRaw.baseAddress!,
                        byteCount: payloadBytes,
                        layer: UInt8(step & 0xFF)
                    )
                }
            }
        }

        var shiftUs: [Double] = []
        shiftUs.reserveCapacity(rounds)
        let t0 = DispatchTime.now().uptimeNanoseconds
        for step in 0..<rounds {
            let s0 = DispatchTime.now().uptimeNanoseconds
            try sendBuf.withUnsafeBytes { sRaw in
                try recvBuf.withUnsafeMutableBytes { rRaw in
                    try ring.pipelineShift(
                        send: sRaw.baseAddress!,
                        recv: rRaw.baseAddress!,
                        byteCount: payloadBytes,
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

        // In 4-stage PP: 1 shift completes 1 token across 4 concurrent streams (aggregate),
        // and 4 shifts complete 1 token per stream.
        let aggTokPerSec = totalSec > 0 ? Double(rounds) / totalSec : 0
        let perStreamTokPerSec = aggTokPerSec / Double(max(1, streams))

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
