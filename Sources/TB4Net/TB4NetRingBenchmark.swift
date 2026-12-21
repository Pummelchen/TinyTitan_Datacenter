import Foundation
import Core
import Transport

public struct TB4NetRingBenchmarkConfiguration: Sendable {
    public let rank: Rank
    public let topology: RingTopology
    public let clusterDigest: Digest
    public let rounds: Int
    public let payloadSizeBytes: Int
    public let warmupRounds: Int
    public let timeoutSeconds: Int

    public init(
        rank: Rank,
        topology: RingTopology,
        clusterDigest: Digest,
        rounds: Int,
        payloadSizeBytes: Int,
        warmupRounds: Int,
        timeoutSeconds: Int = 10
    ) {
        self.rank = rank
        self.topology = topology
        self.clusterDigest = clusterDigest
        self.rounds = rounds
        self.payloadSizeBytes = payloadSizeBytes
        self.warmupRounds = warmupRounds
        self.timeoutSeconds = timeoutSeconds
    }
}

public struct TB4NetLatencySummary: Codable, Equatable, Sendable {
    public let sampleCount: Int
    public let p50Microseconds: Double?
    public let p95Microseconds: Double?
    public let p99Microseconds: Double?

    init(sampleCount: Int, p50Microseconds: Double?, p95Microseconds: Double?, p99Microseconds: Double?) {
        self.sampleCount = sampleCount
        self.p50Microseconds = p50Microseconds
        self.p95Microseconds = p95Microseconds
        self.p99Microseconds = p99Microseconds
    }
}

public struct TB4NetOperationBenchmark: Codable, Equatable, Sendable {
    public let warmup: TB4NetLatencySummary
    public let measured: TB4NetLatencySummary
    public let measuredThroughputMBPerSecond: Double?

    init(
        warmup: TB4NetLatencySummary,
        measured: TB4NetLatencySummary,
        measuredThroughputMBPerSecond: Double?
    ) {
        self.warmup = warmup
        self.measured = measured
        self.measuredThroughputMBPerSecond = measuredThroughputMBPerSecond
    }
}

public enum TB4NetBenchmarkLink: String, Codable, Hashable, Sendable {
    case next
    case previous
}

public struct TB4NetLinkBenchmarkMetrics: Codable, Equatable, Sendable {
    public let link: TB4NetBenchmarkLink
    public let messagesSent: UInt64
    public let messagesReceived: UInt64
    public let retransmissions: UInt64
    public let fecRecovered: UInt64
    public let windowCredits: UInt64
    /// Malformed-packet and wrong-transfer counters; operation failures are thrown by the benchmark.
    public let errors: UInt64

    init(
        link: TB4NetBenchmarkLink,
        messagesSent: UInt64,
        messagesReceived: UInt64,
        retransmissions: UInt64,
        fecRecovered: UInt64,
        windowCredits: UInt64,
        errors: UInt64
    ) {
        self.link = link
        self.messagesSent = messagesSent
        self.messagesReceived = messagesReceived
        self.retransmissions = retransmissions
        self.fecRecovered = fecRecovered
        self.windowCredits = windowCredits
        self.errors = errors
    }
}

public struct TB4NetRingBenchmarkReport: Codable, Equatable, Sendable {
    public let rank: Rank
    public let rounds: Int
    public let payloadSizeBytes: Int
    public let warmupRounds: Int
    public let allReduce: TB4NetOperationBenchmark
    public let allGather: TB4NetOperationBenchmark
    public let links: [TB4NetLinkBenchmarkMetrics]

    init(
        rank: Rank,
        rounds: Int,
        payloadSizeBytes: Int,
        warmupRounds: Int,
        allReduce: TB4NetOperationBenchmark,
        allGather: TB4NetOperationBenchmark,
        links: [TB4NetLinkBenchmarkMetrics]
    ) {
        self.rank = rank
        self.rounds = rounds
        self.payloadSizeBytes = payloadSizeBytes
        self.warmupRounds = warmupRounds
        self.allReduce = allReduce
        self.allGather = allGather
        self.links = links
    }
}

public enum TB4NetRingBenchmarkError: Error, Equatable, Sendable {
    case invalidConfiguration(String)
    case allReduceLengthMismatch(round: Int, expected: Int, actual: Int)
    case allReduceMismatch(round: Int, index: Int, expectedBitPattern: UInt32, actualBitPattern: UInt32)
    case allGatherLengthMismatch(round: Int, expected: Int, actual: Int)
    case allGatherMismatch(round: Int, index: Int, expected: UInt8, actual: UInt8)
}

public enum TB4NetRingBenchmark {
    public static func run(
        configuration: TB4NetRingBenchmarkConfiguration
    ) throws -> TB4NetRingBenchmarkReport {
        guard configuration.rounds > 0,
            configuration.warmupRounds >= 0,
            configuration.warmupRounds <= Int.max - configuration.rounds,
            configuration.payloadSizeBytes > 0,
            configuration.payloadSizeBytes % MemoryLayout<Float>.size == 0,
            configuration.payloadSizeBytes <= Int(WireFrameHeader.maxPayloadBytes),
            configuration.timeoutSeconds > 0
        else {
            throw TB4NetRingBenchmarkError.invalidConfiguration("invalid rounds, warmup, payload, or timeout")
        }
        let connection = try TB4NetRingConnector.connectForBenchmark(
            rank: configuration.rank,
            topology: configuration.topology,
            clusterDigest: configuration.clusterDigest,
            maxPayloadBytes: configuration.payloadSizeBytes,
            timeoutSeconds: configuration.timeoutSeconds
        )
        defer { connection.transport.close() }
        let nextBefore = connection.next.statistics
        let previousBefore = connection.previous.statistics
        let pairMode =
            ProcessInfo.processInfo.environment["TTDD_RING_PAIR"] == "1"
        var allReduceSamples: [Double] = []
        var allGatherSamples: [Double] = []
        let totalRounds = configuration.warmupRounds + configuration.rounds

        for round in 0..<totalRounds {
            var reduced = reduceInput(rank: Int(configuration.rank.rawValue), round: round, payloadSize: configuration.payloadSizeBytes)
            var reducedB = reduceInput(rank: Int(configuration.rank.rawValue), round: round, payloadSize: configuration.payloadSizeBytes)
            let reduceStart = DispatchTime.now().uptimeNanoseconds
            if pairMode {
                try reduced.withUnsafeMutableBufferPointer { a in
                    try reducedB.withUnsafeMutableBufferPointer { b in
                        guard let aBase = a.baseAddress, let bBase = b.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try connection.transport.allReduceFP32Pair(
                            inPlaceA: aBase, inPlaceB: bBase,
                            count: a.count, layer: UInt8(truncatingIfNeeded: round))
                    }
                }
            } else {
                try reduced.withUnsafeMutableBufferPointer { buffer in
                    guard let bufferBase = buffer.baseAddress else {
                        throw TransportError.invalidElementCount(0)
                    }
                    try connection.transport.allReduceFP32(
                        inPlace: bufferBase,
                        count: buffer.count,
                        layer: UInt8(truncatingIfNeeded: round)
                    )
                }
            }
            let reduceMicroseconds = Double(DispatchTime.now().uptimeNanoseconds - reduceStart) / 1_000
            try verifyAllReduce(
                reduced,
                expected: expectedReduce(round: round, payloadSize: configuration.payloadSizeBytes),
                round: round
            )
            if pairMode {
                try verifyAllReduce(
                    reducedB,
                    expected: expectedReduce(round: round, payloadSize: configuration.payloadSizeBytes),
                    round: round
                )
            }

            let gathered = gatherInput(rank: Int(configuration.rank.rawValue), round: round, payloadSize: configuration.payloadSizeBytes)
            var gatherOutput = [UInt8](repeating: 0, count: 4 * configuration.payloadSizeBytes)
            let gatherStart = DispatchTime.now().uptimeNanoseconds
            try gathered.withUnsafeBytes { source in
                try gatherOutput.withUnsafeMutableBytes { output in
                    guard let sourceBase = source.baseAddress, let outputBase = output.baseAddress else {
                        throw TransportError.invalidElementCount(0)
                    }
                    try connection.transport.allGather(
                        local: sourceBase,
                        output: outputBase,
                        chunkBytes: configuration.payloadSizeBytes,
                        layer: UInt8(truncatingIfNeeded: round)
                    )
                }
            }
            let gatherMicroseconds = Double(DispatchTime.now().uptimeNanoseconds - gatherStart) / 1_000
            try verifyAllGather(
                gatherOutput,
                expected: expectedGather(round: round, payloadSize: configuration.payloadSizeBytes),
                round: round
            )

            if round < configuration.warmupRounds {
                allReduceSamples.append(reduceMicroseconds)
                allGatherSamples.append(gatherMicroseconds)
            } else {
                allReduceSamples.append(reduceMicroseconds)
                allGatherSamples.append(gatherMicroseconds)
            }
        }

        let warmupCount = configuration.warmupRounds
        let allReduceWarmup = latencySummary(samples: Array(allReduceSamples.prefix(warmupCount)))
        let allGatherWarmup = latencySummary(samples: Array(allGatherSamples.prefix(warmupCount)))
        let allReduceMeasuredSamples = Array(allReduceSamples.dropFirst(warmupCount))
        let allGatherMeasuredSamples = Array(allGatherSamples.dropFirst(warmupCount))
        let allReduceMeasured = latencySummary(samples: allReduceMeasuredSamples)
        let allGatherMeasured = latencySummary(samples: allGatherMeasuredSamples)
        let reduceThroughput = Self.throughputMBPerSecond(
            payloadSizeBytes: configuration.payloadSizeBytes,
            samplesMicroseconds: allReduceMeasuredSamples
        )
        let gatherThroughput = Self.throughputMBPerSecond(
            payloadSizeBytes: configuration.payloadSizeBytes,
            samplesMicroseconds: allGatherMeasuredSamples
        )
        connection.transport.dumpPhaseTiming()
        return TB4NetRingBenchmarkReport(
            rank: configuration.rank,
            rounds: configuration.rounds,
            payloadSizeBytes: configuration.payloadSizeBytes,
            warmupRounds: configuration.warmupRounds,
            allReduce: TB4NetOperationBenchmark(
                warmup: allReduceWarmup,
                measured: allReduceMeasured,
                measuredThroughputMBPerSecond: reduceThroughput
            ),
            allGather: TB4NetOperationBenchmark(
                warmup: allGatherWarmup,
                measured: allGatherMeasured,
                measuredThroughputMBPerSecond: gatherThroughput
            ),
            links: [
                linkMetrics(.next, before: nextBefore, after: connection.next.statistics),
                linkMetrics(.previous, before: previousBefore, after: connection.previous.statistics)
            ]
        )
    }

    static func verifyAllReduce(_ actual: [Float], expected: [Float], round: Int) throws {
        guard actual.count == expected.count else {
            throw TB4NetRingBenchmarkError.allReduceLengthMismatch(
                round: round, expected: expected.count, actual: actual.count
            )
        }
        for index in actual.indices where actual[index].bitPattern != expected[index].bitPattern {
            throw TB4NetRingBenchmarkError.allReduceMismatch(
                round: round,
                index: index,
                expectedBitPattern: expected[index].bitPattern,
                actualBitPattern: actual[index].bitPattern
            )
        }
    }

    static func verifyAllGather(_ actual: [UInt8], expected: [UInt8], round: Int) throws {
        guard actual.count == expected.count else {
            throw TB4NetRingBenchmarkError.allGatherLengthMismatch(
                round: round, expected: expected.count, actual: actual.count
            )
        }
        for index in actual.indices where actual[index] != expected[index] {
            throw TB4NetRingBenchmarkError.allGatherMismatch(
                round: round,
                index: index,
                expected: expected[index],
                actual: actual[index]
            )
        }
    }

    static func throughputMBPerSecond(
        payloadSizeBytes: Int,
        samplesMicroseconds: [Double]
    ) -> Double? {
        let totalMicroseconds = samplesMicroseconds.reduce(0, +)
        guard !samplesMicroseconds.isEmpty, totalMicroseconds > 0 else { return nil }
        return Double(payloadSizeBytes * samplesMicroseconds.count) / totalMicroseconds
    }

    static func latencySummary(samples: [Double]) -> TB4NetLatencySummary {
        let sorted = samples.sorted()
        return TB4NetLatencySummary(
            sampleCount: sorted.count,
            p50Microseconds: percentile(sorted, fraction: 0.50),
            p95Microseconds: percentile(sorted, fraction: 0.95),
            p99Microseconds: percentile(sorted, fraction: 0.99)
        )
    }

    private static func percentile(_ sorted: [Double], fraction: Double) -> Double? {
        guard !sorted.isEmpty else { return nil }
        let rank = Int((Double(sorted.count) * fraction).rounded(.up))
        return sorted[max(0, min(sorted.count - 1, rank - 1))]
    }

    private static func reduceInput(rank: Int, round: Int, payloadSize: Int) -> [Float] {
        (0..<(payloadSize / MemoryLayout<Float>.size)).map { index in
            reduceValue(rank: rank, index: index, round: round)
        }
    }

    private static func expectedReduce(round: Int, payloadSize: Int) -> [Float] {
        (0..<(payloadSize / MemoryLayout<Float>.size)).map { index in
            let p0 = reduceValue(rank: 0, index: index, round: round)
            let p1 = reduceValue(rank: 1, index: index, round: round)
            let p2 = reduceValue(rank: 2, index: index, round: round)
            let p3 = reduceValue(rank: 3, index: index, round: round)
            return (p0 + p1) + (p2 + p3)
        }
    }

    private static func reduceValue(rank: Int, index: Int, round: Int) -> Float {
        Float((index % 7) + 1) + Float(rank) * 0.25 + Float(round % 4) * 0.0625
    }

    private static func gatherInput(rank: Int, round: Int, payloadSize: Int) -> [UInt8] {
        (0..<payloadSize).map { index in
            // Include the block position so exchanging equal-length halves is observable.
            let position = index ^ (index >> 8) ^ (index >> 16)
            return UInt8(truncatingIfNeeded: position &* 17 &+ rank &* 23 &+ round &* 31)
        }
    }

    private static func expectedGather(round: Int, payloadSize: Int) -> [UInt8] {
        (0..<4).flatMap { rank in
            gatherInput(rank: rank, round: round, payloadSize: payloadSize)
        }
    }

    private static func linkMetrics(
        _ link: TB4NetBenchmarkLink,
        before: TB4NetMessageChannelStats,
        after: TB4NetMessageChannelStats
    ) -> TB4NetLinkBenchmarkMetrics {
        TB4NetLinkBenchmarkMetrics(
            link: link,
            messagesSent: after.messagesSent - before.messagesSent,
            messagesReceived: after.messagesReceived - before.messagesReceived,
            retransmissions: after.retransmissions - before.retransmissions,
            fecRecovered: after.fecRecovered - before.fecRecovered,
            windowCredits: after.windowCredits - before.windowCredits,
            errors: (after.malformedPackets - before.malformedPackets)
                + (after.wrongTransferPackets - before.wrongTransferPackets)
        )
    }
}
