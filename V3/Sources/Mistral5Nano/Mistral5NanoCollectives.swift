import Core
import Foundation
import Transport

public enum Mistral5NanoReductionPhase: Sendable {
    case attention
    case ffn
}

public protocol Mistral5NanoCollectives: AnyObject {
    var rank: Int { get }
    var worldSize: Int { get }
    func allReduce(
        _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
    ) throws -> [Float]
    func allReducePair(
        _ first: [Float], _ second: [Float], layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws -> (first: [Float], second: [Float])
    func allGatherQueries(_ local: [Float]) throws -> [Float]
    func gatherSparseStage(
        localCandidates: [Mistral5NanoIndexerCandidate],
        localQuery: [Float], topK: Int
    ) throws -> (globalTopK: [Int], allQueries: [Float])
    func globalIndexerTopK(
        _ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int
    ) throws -> [Int]
    func allGatherSparsePartials(
        _ local: Mistral5NanoSparsePartial
    ) throws -> [Mistral5NanoSparsePartial]
    func allGatherLogits(_ local: [Float]) throws -> [Float]
    func globalArgmax(localLogits: [Float]) throws -> Int
}

public extension Mistral5NanoCollectives {
    func allReducePair(
        _ first: [Float], _ second: [Float], layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws -> (first: [Float], second: [Float]) {
        (try allReduce(first, layer: layer, phase: phase),
         try allReduce(second, layer: layer, phase: phase))
    }

    func gatherSparseStage(
        localCandidates: [Mistral5NanoIndexerCandidate],
        localQuery: [Float], topK: Int
    ) throws -> (globalTopK: [Int], allQueries: [Float]) {
        let globalTopK = try globalIndexerTopK(localCandidates, topK: topK)
        let allQueries = try allGatherQueries(localQuery)
        return (globalTopK, allQueries)
    }

    func globalArgmax(localLogits: [Float]) throws -> Int {
        let logits = try allGatherLogits(localLogits)
        return try Mistral5NanoSampler.greedy(logits: logits)
    }
}

enum Mistral5NanoCollectiveWire {
    static func encodeCandidates(
        _ candidates: [Mistral5NanoIndexerCandidate], width: Int
    ) throws -> Data {
        guard width > 0, candidates.count <= width else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer candidate width")
        }
        var data = Data(count: width * 8)
        data.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            for index in 0..<width {
                let candidate = index < candidates.count
                    ? candidates[index]
                    : Mistral5NanoIndexerCandidate(score: -.infinity, position: -1)
                base.storeBytes(
                    of: candidate.score, toByteOffset: index * 8, as: Float.self)
                base.storeBytes(
                    of: Int32(candidate.position), toByteOffset: index * 8 + 4,
                    as: Int32.self)
            }
        }
        return data
    }

    static func decodeCandidates(
        _ data: Data, ranks: Int, width: Int
    ) throws -> [[Mistral5NanoIndexerCandidate]] {
        guard ranks > 0, width > 0, data.count == ranks * width * 8 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid candidate gather payload")
        }
        return data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return [] }
            return (0..<ranks).map { rank in
                (0..<width).compactMap { index in
                    let offset = (rank * width + index) * 8
                    let score = base.loadUnaligned(
                        fromByteOffset: offset, as: Float.self)
                    let position = Int(
                        base.loadUnaligned(fromByteOffset: offset + 4, as: Int32.self))
                    guard position >= 0 else { return nil }
                    return Mistral5NanoIndexerCandidate(
                        score: score, position: position)
                }
            }
        }
    }

    static func encodePartial(_ partial: Mistral5NanoSparsePartial) -> Data {
        var data = Data(count: (partial.attended.count + partial.lse.count) * 4)
        data.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            for (index, value) in partial.attended.enumerated() {
                base.storeBytes(
                    of: value, toByteOffset: index * 4, as: Float.self)
            }
            let offset = partial.attended.count * 4
            for (index, value) in partial.lse.enumerated() {
                base.storeBytes(
                    of: value, toByteOffset: offset + index * 4, as: Float.self)
            }
        }
        return data
    }

    static func decodePartials(
        _ data: Data, ranks: Int, headCount: Int, headDim: Int
    ) throws -> [Mistral5NanoSparsePartial] {
        let attendedCount = headCount * headDim
        let perRankFloats = attendedCount + headCount
        guard ranks > 0, headCount > 0, headDim > 0,
            data.count == ranks * perRankFloats * 4
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid sparse partial gather payload")
        }
        return data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return [] }
            return (0..<ranks).map { rank in
                let baseFloat = rank * perRankFloats
                let attended = (0..<attendedCount).map { index in
                    base.loadUnaligned(
                        fromByteOffset: (baseFloat + index) * 4, as: Float.self)
                }
                let lse = (0..<headCount).map { index in
                    base.loadUnaligned(
                        fromByteOffset: (baseFloat + attendedCount + index) * 4,
                        as: Float.self)
                }
                return Mistral5NanoSparsePartial(attended: attended, lse: lse)
            }
        }
    }
}

public final class Mistral5NanoRingCollectives: Mistral5NanoCollectives {
    public let worldSize = Mistral5NanoDCP.worldSize
    private let transport: BidirectionalRingTransport
    private let profileRing =
        ProcessInfo.processInfo.environment["MISTRAL5NANO_PROFILE_RING"] == "1"
    private var ringProfileSeconds: [Mistral5NanoReductionPhase: Double] = [:]
    private var ringProfileCalls: [Mistral5NanoReductionPhase: Int] = [:]
    private var ringProfileBytes: [Mistral5NanoReductionPhase: Int] = [:]
    private let skipAttentionRing =
        ProcessInfo.processInfo.environment["TTDD_MISTRAL_SKIP_ATTN_RING"] == "1"
    private let skipFFNRing =
        ProcessInfo.processInfo.environment["TTDD_MISTRAL_SKIP_FFN_RING"] == "1"
    private let skipAllGather =
        ProcessInfo.processInfo.environment["TTDD_MISTRAL_SKIP_ALL_GATHER"] == "1"

    public var rank: Int { Int(transport.rank.rawValue) }

    public init(transport: BidirectionalRingTransport) {
        self.transport = transport
    }

    deinit {
        guard profileRing, !ringProfileCalls.isEmpty else { return }
        let phases: [Mistral5NanoReductionPhase] = [.attention, .ffn]
        let parts = phases.compactMap { phase -> String? in
            guard let calls = ringProfileCalls[phase], calls > 0 else {
                return nil
            }
            let seconds = ringProfileSeconds[phase] ?? 0
            let bytes = ringProfileBytes[phase] ?? 0
            let name = phase == .attention ? "attention" : "ffn"
            return "\(name)=\(calls)calls/\(seconds)s/\(bytes)bytes"
        }
        let line = "MISTRAL_RING_PROFILE " + parts.joined(separator: " ") + "\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    public func allReduceInPlace(
        pointer: UnsafeMutablePointer<Float>,
        count: Int,
        layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws {
        guard count > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("empty in-place all-reduce payload")
        }
        if skipAllGather
            || (phase == .attention && skipAttentionRing)
            || (phase == .ffn && skipFFNRing)
        {
            return
        }
        let started = profileRing ? Date() : nil
        let flags = phase == .ffn
            ? CausalEventFlags.ringPhaseMoE
            : CausalEventFlags.ringPhaseAttn
        let maxFloatsPerChunk = 524_288 // 2 MiB FP32 / 1 MiB FP16 wire (safely within 4 MiB ring frame)
        var offset = 0
        while offset < count {
            let chunk = min(maxFloatsPerChunk, count - offset)
            try transport.allReduceFP32(
                inPlace: pointer.advanced(by: offset),
                count: chunk,
                layer: UInt8(clamping: layer),
                causalPhaseFlags: flags
            )
            offset += chunk
        }
        if let started {
            let elapsed = Date().timeIntervalSince(started)
            ringProfileSeconds[phase, default: 0] += elapsed
            ringProfileCalls[phase, default: 0] += 1
            ringProfileBytes[phase, default: 0] += count * MemoryLayout<Float>.stride
        }
    }

    public func allReduceAndGatherInPlace(
        reducePointer: UnsafeMutablePointer<Float>,
        reduceCount: Int,
        localShardPointer: UnsafePointer<Float>,
        shardCount: Int,
        gatheredOutPointer: UnsafeMutablePointer<Float>,
        compressShardToBF16: Bool = false,
        layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws {
        guard reduceCount > 0, shardCount > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("empty fused allReduce+allGather payload")
        }
        if skipAllGather
            || (phase == .attention && skipAttentionRing)
            || (phase == .ffn && skipFFNRing)
        {
            for r in 0..<worldSize {
                memcpy(
                    gatheredOutPointer.advanced(by: r * shardCount),
                    localShardPointer,
                    shardCount * MemoryLayout<Float>.stride
                )
            }
            return
        }
        let started = profileRing ? Date() : nil
        let flags = phase == .ffn
            ? CausalEventFlags.ringPhaseMoE
            : CausalEventFlags.ringPhaseAttn
        try transport.allReduceFP32WithGatherFP32(
            inPlace: reducePointer,
            reduceCount: reduceCount,
            localShard: localShardPointer,
            shardCount: shardCount,
            gatheredOut: gatheredOutPointer,
            compressShardToBF16: compressShardToBF16,
            layer: UInt8(clamping: layer),
            causalPhaseFlags: flags
        )
        if let started {
            let elapsed = Date().timeIntervalSince(started)
            ringProfileSeconds[phase, default: 0] += elapsed
            ringProfileCalls[phase, default: 0] += 1
            ringProfileBytes[phase, default: 0] += (reduceCount + shardCount) * MemoryLayout<Float>.stride
        }
    }

    public func allReduce(
        _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
    ) throws -> [Float] {
        guard !values.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("empty all-reduce payload")
        }
        if skipAllGather
            || (phase == .attention && skipAttentionRing)
            || (phase == .ffn && skipFFNRing)
        {
            return values
        }
        var result = values
        let count = result.count
        let started = profileRing ? Date() : nil
        let flags = phase == .ffn
            ? CausalEventFlags.ringPhaseMoE
            : CausalEventFlags.ringPhaseAttn
        try result.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("nil all-reduce buffer")
            }
            try transport.allReduceFP32(
                inPlace: base.assumingMemoryBound(to: Float.self),
                count: count,
                layer: UInt8(clamping: layer),
                causalPhaseFlags: flags)
        }
        if let started {
            let elapsed = Date().timeIntervalSince(started)
            ringProfileSeconds[phase, default: 0] += elapsed
            ringProfileCalls[phase, default: 0] += 1
            ringProfileBytes[phase, default: 0] += count * MemoryLayout<Float>.stride
        }
        return result
    }

    public func allReducePair(
        _ first: [Float], _ second: [Float], layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws -> (first: [Float], second: [Float]) {
        guard first.count == second.count, !first.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "paired all-reduce payloads must be equal and nonempty")
        }
        if skipAllGather
            || (phase == .attention && skipAttentionRing)
            || (phase == .ffn && skipFFNRing)
        {
            return (first, second)
        }
        if !BidirectionalRingTransport.supportsPairedAllReduce(count: first.count) {
            return (
                try allReduce(first, layer: layer, phase: phase),
                try allReduce(second, layer: layer, phase: phase)
            )
        }
        var a = first
        var b = second
        let flags = phase == .ffn
            ? CausalEventFlags.ringPhaseMoE
            : CausalEventFlags.ringPhaseAttn
        try a.withUnsafeMutableBytes { rawA in
            try b.withUnsafeMutableBytes { rawB in
                guard let pointerA = rawA.baseAddress,
                    let pointerB = rawB.baseAddress
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "nil paired all-reduce buffer")
                }
                try transport.allReduceFP32Pair(
                    inPlaceA: pointerA.assumingMemoryBound(to: Float.self),
                    inPlaceB: pointerB.assumingMemoryBound(to: Float.self),
                    count: first.count, layer: UInt8(clamping: layer),
                    causalPhaseFlags: flags)
            }
        }
        return (a, b)
    }

    public func allGatherQueries(_ local: [Float]) throws -> [Float] {
        try allGatherFloats(local)
    }

    public func gatherSparseStage(
        localCandidates: [Mistral5NanoIndexerCandidate],
        localQuery: [Float], topK: Int
    ) throws -> (globalTopK: [Int], allQueries: [Float]) {
        guard !localQuery.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "empty sparse query gather payload")
        }
        let candidatePayload = try Mistral5NanoCollectiveWire.encodeCandidates(
            localCandidates, width: topK)
        let queryPayload = localQuery.withUnsafeBytes { Data($0) }
        var local = Data()
        local.reserveCapacity(candidatePayload.count + queryPayload.count)
        local.append(candidatePayload)
        local.append(queryPayload)
        let gathered = try gatherBytes(local)
        let recordBytes = local.count
        guard recordBytes > queryPayload.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid sparse stage gather layout")
        }
        let candidateBytes = candidatePayload.count
        var packedCandidates = Data()
        packedCandidates.reserveCapacity(worldSize * candidateBytes)
        var allQueries = [Float]()
        allQueries.reserveCapacity(worldSize * localQuery.count)
        for rank in 0..<worldSize {
            let base = rank * recordBytes
            packedCandidates.append(
                gathered[base..<(base + candidateBytes)])
            let queryStart = base + candidateBytes
            let queryEnd = queryStart + queryPayload.count
            gathered[queryStart..<queryEnd].withUnsafeBytes { raw in
                let values = (0..<(queryPayload.count / 4)).map { index in
                    raw.loadUnaligned(
                        fromByteOffset: index * 4, as: Float.self)
                }
                allQueries.append(contentsOf: values)
            }
        }
        let candidateLists = try Mistral5NanoCollectiveWire.decodeCandidates(
            packedCandidates, ranks: worldSize, width: topK)
        let globalTopK = try Mistral5NanoTopKMerge.merge(
            candidateLists, topK: topK)
        return (globalTopK, allQueries)
    }

    public func globalIndexerTopK(
        _ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int
    ) throws -> [Int] {
        let payload = try Mistral5NanoCollectiveWire.encodeCandidates(
            localCandidates, width: topK)
        let gathered = try gatherBytes(payload)
        let candidates = try Mistral5NanoCollectiveWire.decodeCandidates(
            gathered, ranks: worldSize, width: topK)
        return try Mistral5NanoTopKMerge.merge(candidates, topK: topK)
    }

    public func allGatherSparsePartials(
        _ local: Mistral5NanoSparsePartial
    ) throws -> [Mistral5NanoSparsePartial] {
        let headCount = local.lse.count
        guard headCount > 0,
            local.attended.count == headCount * 256
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid local sparse partial")
        }
        let gathered = try gatherBytes(Mistral5NanoCollectiveWire.encodePartial(local))
        return try Mistral5NanoCollectiveWire.decodePartials(
            gathered, ranks: worldSize, headCount: headCount, headDim: 256)
    }

    public func allGatherLogits(_ local: [Float]) throws -> [Float] {
        if skipAllGather { return local }
        return try allGatherFloats(local)
    }

    public func globalArgmax(localLogits: [Float]) throws -> Int {
        guard !localLogits.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "empty local logits for argmax")
        }
        var localBestValue = -Float.infinity
        var localBestIndex = 0
        for index in localLogits.indices {
            let value = localLogits[index].isNaN
                ? -Float.infinity : localLogits[index]
            if value > localBestValue {
                localBestValue = value
                localBestIndex = index
            }
        }
        var record = Data(count: 8)
        record.withUnsafeMutableBytes { raw in
            let valueBits = localBestValue.bitPattern
            let indexBits = UInt32(localBestIndex)
            raw.storeBytes(of: valueBits, toByteOffset: 0, as: UInt32.self)
            raw.storeBytes(of: indexBits, toByteOffset: 4, as: UInt32.self)
        }
        let gathered = try gatherBytes(record)
        var bestValue = -Float.infinity
        var bestGlobalIndex = Int.max
        for rank in 0..<worldSize {
            gathered.withUnsafeBytes { raw in
                let base = rank * 8
                let valueBits = raw.loadUnaligned(
                    fromByteOffset: base, as: UInt32.self)
                let indexBits = raw.loadUnaligned(
                    fromByteOffset: base + 4, as: UInt32.self)
                let value = Float(bitPattern: valueBits)
                let globalIndex = rank * localLogits.count + Int(indexBits)
                if value > bestValue
                    || (value == bestValue && globalIndex < bestGlobalIndex)
                {
                    bestValue = value
                    bestGlobalIndex = globalIndex
                }
            }
        }
        guard bestValue.isFinite else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "distributed argmax found no finite logits")
        }
        return bestGlobalIndex
    }

    private func allGatherFloats(_ local: [Float]) throws -> [Float] {
        guard !local.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("empty all-gather payload")
        }
        let gathered = try gatherBytes(local.withUnsafeBytes { Data($0) })
        return gathered.withUnsafeBytes { raw in
            (0..<(gathered.count / 4)).map { index in
                raw.loadUnaligned(
                    fromByteOffset: index * 4, as: Float.self)
            }
        }
    }

    /// Raw rank-0 broadcast to all ranks using the ring's unidirectional 2-hop fast path.
    /// All ranks pass the same `buffer`; root rank's bytes overwrite every rank's buffer.
    public func broadcastRaw(
        rootRank: Int = 0,
        buffer: UnsafeMutableRawPointer,
        byteCount: Int,
        layer: UInt8 = 0xFF
    ) throws {
        guard byteCount > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("empty raw broadcast")
        }
        if skipAllGather { return }
        let root = Rank(rawValue: UInt8(clamping: rootRank)) ?? .zero
        let stepMax = transport.maxPayloadBytes
        var offset = 0
        while offset < byteCount {
            let sub = min(stepMax, byteCount - offset)
            try transport.broadcastFast(
                root: root, buffer: buffer.advanced(by: offset),
                byteCount: sub, layer: layer)
            offset += sub
        }
    }

    /// Raw zero-copy all-gather across the 4-rank ring (`output` must have capacity `4 * chunkBytes`).
    /// Chunks large payloads automatically if `chunkBytes > transport.maxPayloadBytes`.
    public func allGatherRaw(
        local: UnsafeRawPointer,
        output: UnsafeMutableRawPointer,
        chunkBytes: Int,
        layer: UInt8 = 0xFF
    ) throws {
        guard chunkBytes > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("empty raw all-gather")
        }
        if skipAllGather {
            for r in 0..<worldSize {
                memcpy(output.advanced(by: r * chunkBytes), local, chunkBytes)
            }
            return
        }
        if chunkBytes <= transport.maxPayloadBytes {
            try transport.allGather(local: local, output: output, chunkBytes: chunkBytes, layer: layer)
            return
        }
        // Chunked all-gather reassembled into rank-major `[worldSize, chunkBytes]` layout:
        let stepMax = transport.maxPayloadBytes
        var temp = [UInt8](repeating: 0, count: worldSize * stepMax)
        var offset = 0
        while offset < chunkBytes {
            let sub = min(stepMax, chunkBytes - offset)
            try temp.withUnsafeMutableBytes { raw in
                guard let dst = raw.baseAddress else { return }
                try transport.allGather(
                    local: local.advanced(by: offset),
                    output: dst,
                    chunkBytes: sub,
                    layer: layer
                )
                for r in 0..<worldSize {
                    memcpy(
                        output.advanced(by: r * chunkBytes + offset),
                        dst.advanced(by: r * sub),
                        sub
                    )
                }
            }
            offset += sub
        }
    }

    private func gatherBytes(_ local: Data) throws -> Data {
        guard !local.isEmpty, local.count <= transport.maxPayloadBytes else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "all-gather payload exceeds ring capacity")
        }
        var members = Data(count: worldSize * local.count)
        try local.withUnsafeBytes { source in
            try members.withUnsafeMutableBytes { destination in
                guard let sourceBase = source.baseAddress,
                    let destinationBase = destination.baseAddress
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "nil all-gather buffer")
                }
                try transport.allGather(
                    local: sourceBase, output: destinationBase,
                    chunkBytes: local.count, layer: 0xFF)
            }
        }
        return members
    }
}
