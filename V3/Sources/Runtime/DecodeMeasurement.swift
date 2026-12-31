import Foundation
import Core
import Transport

public enum DecodeMeasurementError: Error, Equatable {
    case unavailableCounter(String)
    case invalidCounter(String)
    case rankDisagreement
    case oversizedReport
    case measurementEncodingFailed
}

/// Measures one contiguous sequence of completed target decode steps. The first token produced by prefill is excluded.
public struct DecodeMeasurementWindow {
    public let warmup: Int
    public let limit: Int?
    public private(set) var count = 0
    public private(set) var firstPosition: Int?
    public private(set) var nanoseconds: UInt64 = 0
    private var start: UInt64?

    public init(warmup: Int, limit: Int?) {
        self.warmup = warmup
        self.limit = limit
    }

    public mutating func record(step: Int, position: Int, startedAt: UInt64, finishedAt: UInt64) {
        guard step > warmup, limit.map({ count < $0 }) ?? true else { return }
        if start == nil {
            start = startedAt
            firstPosition = position
        }
        count += 1
        nanoseconds = finishedAt - (start ?? startedAt)
    }
}

public struct RankDecodeMeasurement: Codable, Equatable, Sendable {
    public let rank: UInt8
    public let runDigest: Core.Digest
    public let measuredSteps: Int
    public let firstMeasuredPosition: Int?
    public let measuredNanoseconds: UInt64
    public let prefillLifetimePeakBytes: UInt64
    public let lifetimePeakBytes: UInt64
    public let initialSwapUsedBytes: UInt64
    public let finalSwapUsedBytes: UInt64
    public let hostPagesSwappedOut: UInt64

    public init(
        rank: UInt8, runDigest: Core.Digest, window: DecodeMeasurementWindow,
        prefillLifetimePeakBytes: UInt64, lifetimePeakBytes: UInt64,
        initialSwapUsedBytes: UInt64, finalSwapUsedBytes: UInt64, hostPagesSwappedOut: UInt64
    ) {
        self.rank = rank
        self.runDigest = runDigest
        self.measuredSteps = window.count
        self.firstMeasuredPosition = window.firstPosition
        self.measuredNanoseconds = window.nanoseconds
        self.prefillLifetimePeakBytes = prefillLifetimePeakBytes
        self.lifetimePeakBytes = lifetimePeakBytes
        self.initialSwapUsedBytes = initialSwapUsedBytes
        self.finalSwapUsedBytes = finalSwapUsedBytes
        self.hostPagesSwappedOut = hostPagesSwappedOut
    }
}

public struct ClusterDecodeMeasurement: Codable, Equatable, Sendable {
    /// 5,222.4 MiB: the 5,120 MiB zero-swap ceiling plus the 102.4 MiB the
    /// router, PLE-key, QSA-indexer, hyper-connection and GDN a/b groups cost
    /// when they are promoted to bf16. The expert cache budget is unchanged.
    public static let maximumPhysicalFootprintBytes: UInt64 = 5_476_083_302

    public let warmupStepsRequested: Int
    public let windowStepsRequested: Int?
    public let ranks: [RankDecodeMeasurement]
    public let slowestRankTokensPerSecond: Double
    public let windowComplete: Bool
    public let allRanksWithinMemoryAndSwapLimits: Bool

    public init(warmup: Int, limit: Int?, ranks: [RankDecodeMeasurement]) throws {
        guard ranks.count == 4, let first = ranks.first,
            ranks.enumerated().allSatisfy({ index, rank in
                Int(rank.rank) == index && rank.runDigest == first.runDigest
                    && rank.measuredSteps == first.measuredSteps && rank.firstMeasuredPosition == first.firstMeasuredPosition
            })
        else { throw DecodeMeasurementError.rankDisagreement }
        self.ranks = ranks
        self.warmupStepsRequested = warmup
        self.windowStepsRequested = limit
        self.windowComplete = limit.map { first.measuredSteps == $0 } ?? false
        let elapsed = ranks.map(\.measuredNanoseconds).max() ?? 0
        self.slowestRankTokensPerSecond = elapsed > 0 ? Double(first.measuredSteps) * 1e9 / Double(elapsed) : 0
        self.allRanksWithinMemoryAndSwapLimits = ranks.allSatisfy {
            $0.lifetimePeakBytes > 0
                && $0.lifetimePeakBytes <= Self.maximumPhysicalFootprintBytes
                && $0.initialSwapUsedBytes == 0 && $0.finalSwapUsedBytes == 0 && $0.hostPagesSwappedOut == 0
        }
    }
}

extension DistributedCoordinatedTransport {
    public func gatherRunMeasurements(_ local: RankDecodeMeasurement) throws -> [RankDecodeMeasurement] {
        let width = 1024
        // A fixed-width frame with a status byte keeps every rank inside the
        // same collective: a local encoding failure or oversized report becomes
        // data in the gather, never an early throw while peers are blocked in it.
        // Status 0 is a complete report, 1 is oversized, 2 is an encode failure.
        var frame = Data(repeating: 0x20, count: width)
        var status: UInt8 = 0
        do {
            let encoded = try CanonicalJSON.encode(local)
            if encoded.count <= width - 1 {
                frame[0] = 0
                frame.replaceSubrange(1..<(1 + encoded.count), with: encoded)
            } else {
                status = 1
            }
        } catch {
            status = 2
        }
        frame[0] = status
        let all = try gatherBytes(frame)
        var oversized = false
        var encodingFailed = false
        for rank in 0..<4 {
            let rankStatus = all[rank * width]
            if rankStatus == 1 { oversized = true }
            if rankStatus != 0 && rankStatus != 1 { encodingFailed = true }
        }
        if encodingFailed { throw DecodeMeasurementError.measurementEncodingFailed }
        if oversized { throw DecodeMeasurementError.oversizedReport }
        return try (0..<4).map { rank in
            let start = rank * width + 1
            let end = (rank + 1) * width
            return try JSONDecoder().decode(
                RankDecodeMeasurement.self, from: all.subdata(in: start..<end))
        }
    }
}
