import Foundation
import Core
import Transport

public protocol DistributedRunnerTransporting: AnyObject, DistributedPLEAllGathering {
    func broadcastFP32(_ values: inout [Float], root: Rank) throws
    func broadcastFP16Fast(_ values: inout [Float16], root: Rank) throws
    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16]
    func globalArgmax(localLogit: Float, localToken: Int) throws -> (logit: Float, token: Int)
    /// All-gather every rank's local top-k candidates for sampling.
    func globalTopK(_ local: [SamplingCandidate]) throws -> [SamplingCandidate]
    /// Combine `(max, Σexp(logit − max))` across ranks, for log probabilities.
    func globalLogSumExp(localMax: Float, localSumExp: Float) throws -> (max: Float, sumExp: Float)
    func abort() throws
    func gatherCheckpointDigests(_ digest: Core.Digest) throws -> [Core.Digest]
    func checkpointBarrier(position: Int) throws
}

extension DistributedRunnerTransporting {
    /// Sampling is opt-in per request; a transport that only carries the argmax
    /// must fail rather than silently sample one shard.
    public func globalTopK(_ local: [SamplingCandidate]) throws -> [SamplingCandidate] {
        throw DistributedBackendError.invalidShape("transport does not implement globalTopK")
    }

    public func globalLogSumExp(
        localMax: Float, localSumExp: Float
    ) throws -> (max: Float, sumExp: Float) {
        throw DistributedBackendError.invalidShape("transport does not implement globalLogSumExp")
    }

    public func broadcastFP16Fast(_ values: inout [Float16], root: Rank) throws {
        var fp32 = values.map(Float.init)
        try broadcastFP32(&fp32, root: root)
        values = fp32.map(Float16.init)
    }
}

public protocol DistributedAborting {
    func abortDistributed() throws
}

extension BidirectionalRingTransport: DistributedAborting {
    public func abortDistributed() throws { try abort() }
}

extension BidirectionalRingTransport: DistributedRunnerTransporting {
    public func gatherCheckpointDigests(_ digest: Core.Digest) throws -> [Core.Digest] {
        let width = digest.bytes.count
        let members = try gatherBytes(digest.bytes)
        return try (0..<4).map { rank in
            try Core.Digest(bytes: members.subdata(in: rank * width..<(rank + 1) * width))
        }
    }

    fileprivate func gatherBytes(_ local: Data) throws -> Data {
        guard !local.isEmpty, local.count <= maxPayloadBytes else {
            throw DistributedBackendError.invalidShape("invalid all-gather payload size")
        }
        var members = Data(count: 4 * local.count)
        try local.withUnsafeBytes { source in
            try members.withUnsafeMutableBytes { destination in
                guard let sourceBase = source.baseAddress, let destinationBase = destination.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try allGather(local: sourceBase, output: destinationBase, chunkBytes: local.count)
            }
        }
        return members
    }

    public func broadcastFP32(_ values: inout [Float], root: Rank) throws {
        guard !values.isEmpty else {
            throw DistributedBackendError.invalidShape("empty broadcastFP32 payload")
        }
        try values.withUnsafeMutableBytes { buffer in
            guard let base = buffer.baseAddress else {
                throw DistributedBackendError.invalidShape("nil broadcastFP32 baseAddress")
            }
            try broadcast(root: root, buffer: base, byteCount: buffer.count)
        }
    }

    public func broadcastFP16Fast(_ values: inout [Float16], root: Rank) throws {
        guard !values.isEmpty else {
            throw DistributedBackendError.invalidShape("empty broadcastFP16Fast payload")
        }
        try values.withUnsafeMutableBytes { buffer in
            guard let base = buffer.baseAddress else {
                throw DistributedBackendError.invalidShape("nil broadcastFP16Fast baseAddress")
            }
            try broadcastFast(root: root, buffer: base, byteCount: buffer.count)
        }
    }

    public func globalArgmax(localLogit: Float, localToken: Int) throws -> (logit: Float, token: Int) {
        guard localToken >= 0, localToken <= Int(UInt32.max) else {
            throw TransportError.checkpointMismatch(localToken)
        }
        let result = try globalArgmax(localLogit: localLogit, localToken: UInt32(localToken))
        return (result.logit, Int(result.token))
    }

    public func globalLogSumExp(
        localMax: Float, localSumExp: Float
    ) throws -> (max: Float, sumExp: Float) {
        var payload = Data(count: 8)
        payload.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            base.storeBytes(of: localMax, toByteOffset: 0, as: Float.self)
            base.storeBytes(of: localSumExp, toByteOffset: 4, as: Float.self)
        }
        let members = try gatherBytes(payload)
        var globalMax = -Float.infinity
        members.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for rank in 0..<4 {
                let value = base.loadUnaligned(fromByteOffset: rank * 8, as: Float.self)
                if value > globalMax { globalMax = value }
            }
        }
        guard globalMax.isFinite else {
            throw DistributedBackendError.invalidShape("non-finite log-sum-exp maximum")
        }
        var total = 0.0
        members.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for rank in 0..<4 {
                let rankMax = base.loadUnaligned(fromByteOffset: rank * 8, as: Float.self)
                let rankSum = base.loadUnaligned(fromByteOffset: rank * 8 + 4, as: Float.self)
                total += exp(Double(rankMax - globalMax)) * Double(rankSum)
            }
        }
        guard total.isFinite, total > 0 else {
            throw DistributedBackendError.invalidShape("invalid log-sum-exp total")
        }
        return (globalMax, Float(total))
    }

    public func globalTopK(_ local: [SamplingCandidate]) throws -> [SamplingCandidate] {
        // Fixed width so every rank gathers the same payload regardless of how
        // many finite candidates its shard produced.
        let width = SamplingConfiguration.maxCandidates
        guard !local.isEmpty, local.count <= width else {
            throw DistributedBackendError.invalidShape("invalid top-k payload")
        }
        var padded = local
        while padded.count < width {
            padded.append(SamplingCandidate(logit: -.infinity, token: .max))
        }
        var payload = Data(count: width * 8)
        payload.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            for (index, candidate) in padded.enumerated() {
                base.storeBytes(of: candidate.logit, toByteOffset: index * 8, as: Float.self)
                base.storeBytes(of: candidate.token, toByteOffset: index * 8 + 4, as: UInt32.self)
            }
        }
        let members = try gatherBytes(payload)
        var merged: [SamplingCandidate] = []
        merged.reserveCapacity(4 * width)
        members.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for index in 0..<(4 * width) {
                let logit = base.loadUnaligned(fromByteOffset: index * 8, as: Float.self)
                let token = base.loadUnaligned(fromByteOffset: index * 8 + 4, as: UInt32.self)
                merged.append(SamplingCandidate(logit: logit, token: token))
            }
        }
        return merged
    }
}

public final class DistributedCoordinatedTransport: DistributedRunnerTransporting, DistributedFP32AllReducing,
    DistributedRoutedActivationAllGathering, @unchecked Sendable
{
    private let lock = NSLock()
    private var transport: BidirectionalRingTransport?
    private let reconnect: () throws -> BidirectionalRingTransport

    public init(
        transport: BidirectionalRingTransport,
        reconnect: @escaping () throws -> BidirectionalRingTransport
    ) {
        self.transport = transport
        self.reconnect = reconnect
    }

    private func current() throws -> BidirectionalRingTransport {
        lock.lock()
        if let transport {
            lock.unlock()
            return transport
        }
        lock.unlock()
        let connected = try reconnect()
        lock.lock()
        if let existing = transport {
            lock.unlock()
            connected.close()
            return existing
        }
        transport = connected
        lock.unlock()
        return connected
    }

    public var validatesFiniteReductionOutput: Bool { true }

    public func allReduceFP32(
        _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
    ) throws {
        let count = values.count
        guard count > 0 else {
            throw DistributedBackendError.invalidShape("empty allReduceFP32 payload")
        }
        let pFlag = phase == .moe ? CausalEventFlags.ringPhaseMoE : CausalEventFlags.ringPhaseAttn
        try values.withUnsafeMutableBytes { buffer in
            guard let base = buffer.baseAddress else {
                throw DistributedBackendError.invalidShape("nil allReduceFP32 baseAddress")
            }
            try current().allReduceFP32(
                inPlace: base.assumingMemoryBound(to: Float.self),
                count: count, layer: layer, causalPhaseFlags: pFlag
            )
        }
    }

    public func allReduceFP32Buffer(
        inPlace ptr: UnsafeMutablePointer<Float>, count: Int,
        layer: UInt8, phase: DistributedReductionPhase
    ) throws {
        guard count > 0 else {
            throw DistributedBackendError.invalidShape("empty allReduceFP32Buffer payload")
        }
        let pFlag = phase == .moe ? CausalEventFlags.ringPhaseMoE : CausalEventFlags.ringPhaseAttn
        try current().allReduceFP32(inPlace: ptr, count: count, layer: layer, causalPhaseFlags: pFlag)
    }

    public func calibrateClockOffsets(warmupRounds: Int = 8, measuredRounds: Int = 64) throws -> [CausalClockLinkSample] {
        try current().calibrateClockOffsets(warmupRounds: warmupRounds, measuredRounds: measuredRounds)
    }

    public func broadcastFP32(_ values: inout [Float], root: Rank) throws {
        try current().broadcastFP32(&values, root: root)
    }

    public func broadcastFP16Fast(_ values: inout [Float16], root: Rank) throws {
        try current().broadcastFP16Fast(&values, root: root)
    }

    public func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        try current().allGatherPLEFP16(local)
    }

    public func allGatherRoutedActivationsFP16(_ local: [Float16], layer: UInt8) throws -> [Float16] {
        try current().allGatherRoutedActivationsFP16(local, layer: layer)
    }

    public func globalArgmax(localLogit: Float, localToken: Int) throws -> (logit: Float, token: Int) {
        try current().globalArgmax(localLogit: localLogit, localToken: localToken)
    }

    public func globalTopK(_ local: [SamplingCandidate]) throws -> [SamplingCandidate] {
        try current().globalTopK(local)
    }

    public func globalLogSumExp(
        localMax: Float, localSumExp: Float
    ) throws -> (max: Float, sumExp: Float) {
        try current().globalLogSumExp(localMax: localMax, localSumExp: localSumExp)
    }

    public func abortDistributed() throws { try abort() }

    public func abort() throws {
        lock.lock()
        let active = self.transport
        self.transport = nil
        lock.unlock()
        guard let active else { return }
        try active.abort()
    }

    func gatherBytes(_ local: Data) throws -> Data {
        try current().gatherBytes(local)
    }

    public func gatherCheckpointDigests(_ digest: Core.Digest) throws -> [Core.Digest] {
        try current().gatherCheckpointDigests(digest)
    }

    public func checkpointBarrier(position: Int) throws {
        try current().checkpointBarrier(position: position)
    }
}
