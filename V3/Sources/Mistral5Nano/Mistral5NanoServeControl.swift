import Foundation
import Package
import Transport

/// Per-sequence sampling parameters in a serve request.
public struct Mistral5NanoServeSampling: Equatable, Sendable {
    public let temperature: Float
    public let topK: Int?
    public let topP: Float
    public let minP: Float
    public let seed: UInt64
    /// Capture the chosen token's log probability and optional top alternatives.
    public let captureLogprobs: Bool
    public let topLogprobs: Int

    public init(
        temperature: Float, topK: Int? = Mistral5NanoSamplingPolicy.topK,
        topP: Float = Mistral5NanoSamplingPolicy.topP,
        minP: Float = Mistral5NanoSamplingPolicy.minP, seed: UInt64,
        captureLogprobs: Bool = false, topLogprobs: Int = 0
    ) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.seed = seed
        self.captureLogprobs = captureLogprobs
        self.topLogprobs = topLogprobs
    }
}

/// One batched serve request broadcast by rank 0.
public struct MistralServePrefixMilestone: Sendable, Equatable {
    public let position: Int
    public let ttlSeconds: Double?

    public init(position: Int, ttlSeconds: Double? = nil) {
        self.position = position
        self.ttlSeconds = ttlSeconds
    }
}

public struct Mistral5NanoServeRequest: Sendable {
    public let requestID: Int
    public let prompts: [[Int]]
    public let maxTokens: [Int]
    public let samplings: [Mistral5NanoServeSampling]
    public let eosID: Int
    /// Request-level prefix-cache switch mirrored from the URL API's
    /// `prompt_cache_options` / Anthropic `cache_control` policy.
    public let allowPrefixCache: Bool
    /// True when rank 0 armed a token-level grammar mask for this request.
    public let constraintActive: Bool
    /// Per-prompt pinned checkpoints requested by the prompt composition
    /// (exact end of the invisible system+tools preamble and client cache breakpoints).
    public let prefixMilestones: [[MistralServePrefixMilestone]]

    public init(
        requestID: Int, prompts: [[Int]], maxTokens: [Int],
        samplings: [Mistral5NanoServeSampling], eosID: Int,
        allowPrefixCache: Bool = true, constraintActive: Bool = false,
        prefixMilestones: [[MistralServePrefixMilestone]] = []
    ) {
        self.requestID = requestID
        self.prompts = prompts
        self.maxTokens = maxTokens
        self.samplings = samplings
        self.eosID = eosID
        self.allowPrefixCache = allowPrefixCache
        self.constraintActive = constraintActive
        self.prefixMilestones = prefixMilestones
    }

    public init(
        requestID: Int, prompts: [[Int]], maxTokens: Int,
        temperature: Float, topK: Int?, seed: UInt64, eosID: Int,
        allowPrefixCache: Bool = true, constraintActive: Bool = false,
        prefixMilestones: [[MistralServePrefixMilestone]] = []
    ) {
        self.requestID = requestID
        self.prompts = prompts
        self.maxTokens = [Int](repeating: maxTokens, count: prompts.count)
        self.samplings = [Mistral5NanoServeSampling](
            repeating: Mistral5NanoServeSampling(
                temperature: temperature, topK: topK,
                topP: Mistral5NanoSamplingPolicy.topP,
                minP: Mistral5NanoSamplingPolicy.minP, seed: seed),
            count: prompts.count)
        self.eosID = eosID
        self.allowPrefixCache = allowPrefixCache
        self.constraintActive = constraintActive
        self.prefixMilestones = prefixMilestones
    }
}

/// Rank-0-driven request control over the TB4 ring all-gather. Every rank must
/// call `broadcast` for each header; the workers arrive with an all-zero header
/// and receive rank 0's request. Prompts follow the header in fixed-size
/// all-gather chunks.
public final class Mistral5NanoServeControl: @unchecked Sendable {
    public static let headerWords = 152
    private static let maxPrefixMilestonesPerSequence = 4
    public static let maximumSequences = 8
    public static let defaultPromptChunkTokens = 4_096

    private let transport: BidirectionalRingTransport
    private let rank: Int
    private let worldSize: Int

    public init(transport: BidirectionalRingTransport, rank: Int, worldSize: Int = 4) {
        self.transport = transport
        self.rank = rank
        self.worldSize = worldSize
    }

    /// Broadcast a request from rank 0, or a shutdown command when `request` is
    /// nil. Workers must pass nil and wait for rank 0's header.
    public func broadcast(
        request: Mistral5NanoServeRequest?,
        promptChunkTokens: Int = Mistral5NanoServeControl.defaultPromptChunkTokens
    ) throws -> Mistral5NanoServeRequest? {
        guard promptChunkTokens > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "serve prompt chunk size must be positive")
        }
        var header = [Float](repeating: 0, count: Self.headerWords)
        if rank == 0, let request {
            guard request.prompts.count <= Self.maximumSequences,
                request.prompts.count == request.maxTokens.count,
                request.prompts.count == request.samplings.count,
                !request.prompts.isEmpty
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "serve request arrays do not match prompt count")
            }
            header[0] = 1
            header[1] = Float(bitPattern: UInt32(truncatingIfNeeded: request.requestID))
            header[2] = Float(request.prompts.count)
            header[3] = Float(bitPattern: UInt32(truncatingIfNeeded: request.eosID))
            var total = 0
            for (index, prompt) in request.prompts.enumerated() {
                guard !prompt.isEmpty,
                    prompt.count <= Int(UInt32.max),
                    request.maxTokens[index] > 0
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "serve prompt must be nonempty and fit UInt32")
                }
                header[5 + index] = Float(bitPattern: UInt32(prompt.count))
                header[13 + index] = Float(bitPattern:
                    UInt32(clamping: request.maxTokens[index]))
                header[21 + index] = Float(bitPattern:
                    request.samplings[index].temperature.bitPattern)
                header[29 + index] = Float(bitPattern:
                    UInt32(truncatingIfNeeded: request.samplings[index].topK ?? -1))
                header[37 + index] = Float(bitPattern:
                    UInt32(truncatingIfNeeded: request.samplings[index].seed >> 32))
                header[45 + index] = Float(bitPattern:
                    UInt32(truncatingIfNeeded: request.samplings[index].seed))
                header[53 + index] = Float(bitPattern:
                    request.samplings[index].topP.bitPattern)
                header[61 + index] = Float(bitPattern:
                    request.samplings[index].minP.bitPattern)
                header[72 + index] = request.samplings[index].captureLogprobs ? 1 : 0
                header[80 + index] = Float(bitPattern:
                    UInt32(clamping: request.samplings[index].topLogprobs))
                total += prompt.count
            }
            header[4] = Float(bitPattern: UInt32(truncatingIfNeeded: total))
            header[69] = request.allowPrefixCache ? 1 : 0
            header[70] = request.constraintActive ? 1 : 0
            for index in 0..<request.prompts.count {
                let milestones = index < request.prefixMilestones.count
                    ? Array(request.prefixMilestones[index].prefix(Self.maxPrefixMilestonesPerSequence))
                    : []
                for slot in 0..<Self.maxPrefixMilestonesPerSequence {
                    guard slot < milestones.count else { continue }
                    let milestone = milestones[slot]
                    header[88 + index * Self.maxPrefixMilestonesPerSequence + slot] =
                        Float(bitPattern: UInt32(truncatingIfNeeded: milestone.position))
                    header[120 + index * Self.maxPrefixMilestonesPerSequence + slot] =
                        milestone.ttlSeconds.map { $0 > 0 ? Float($0) : -1.0 } ?? -1.0
                }
            }
        }
        let headerData = header.withUnsafeBytes { Data($0) }
        var gatheredHeader = Data(count: worldSize * headerData.count)
        try headerData.withUnsafeBytes { source in
            try gatheredHeader.withUnsafeMutableBytes { destination in
                guard let src = source.baseAddress,
                    let dst = destination.baseAddress
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "serve header gather buffer is nil")
                }
                try transport.allGather(
                    local: src, output: dst,
                    chunkBytes: headerData.count, layer: 0xFE)
            }
        }
        let rootHeader = gatheredHeader.withUnsafeBytes { raw -> [Float] in
            (0..<Self.headerWords).map { index in
                raw.loadUnaligned(
                    fromByteOffset: index * 4, as: Float.self)
            }
        }
        let command = Int(rootHeader[0])
        guard command != 0 else { return nil }
        guard command == 1 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "unknown Mistral serve control command")
        }
        let sequenceCount = Int(rootHeader[2])
        guard sequenceCount > 0, sequenceCount <= Self.maximumSequences else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid Mistral serve sequence count")
        }
        let eosID = Int(rootHeader[3].bitPattern)
        let totalPrompt = Int(rootHeader[4].bitPattern)
        guard totalPrompt > 0, totalPrompt <= Mistral5NanoModelGeometry.contextLength * Self.maximumSequences else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "Mistral serve prompt count \(totalPrompt) is out of bounds")
        }
        var promptCounts: [Int] = []
        var maxTokens: [Int] = []
        var samplings: [Mistral5NanoServeSampling] = []
        var prefixMilestones: [[MistralServePrefixMilestone]] = []
        for index in 0..<sequenceCount {
            let count = Int(rootHeader[5 + index].bitPattern)
            let limit = Int(rootHeader[13 + index].bitPattern)
            let temperature = Float(bitPattern: rootHeader[21 + index].bitPattern)
            let topKRaw = Int32(bitPattern: rootHeader[29 + index].bitPattern)
            let topK = topKRaw < 0 ? nil : Int(topKRaw)
            let seed = UInt64(rootHeader[37 + index].bitPattern) << 32
                | UInt64(rootHeader[45 + index].bitPattern)
            let topP = Float(bitPattern: rootHeader[53 + index].bitPattern)
            let minP = Float(bitPattern: rootHeader[61 + index].bitPattern)
            let captureLogprobs = rootHeader[72 + index].bitPattern != 0
            let topLogprobs = Int(rootHeader[80 + index].bitPattern)
            guard count > 0, limit > 0 else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "Mistral serve prompt/max-token count must be positive")
            }
            var milestones: [MistralServePrefixMilestone] = []
            for slot in 0..<Self.maxPrefixMilestonesPerSequence {
                let rawPosition = rootHeader[88 + index * Self.maxPrefixMilestonesPerSequence + slot]
                    .bitPattern
                guard rawPosition != 0 else { continue }
                let rawTTL = rootHeader[120 + index * Self.maxPrefixMilestonesPerSequence + slot]
                let ttl = rawTTL > 0 ? Double(rawTTL) : nil
                milestones.append(
                    MistralServePrefixMilestone(position: Int(rawPosition), ttlSeconds: ttl))
            }
            promptCounts.append(count)
            maxTokens.append(limit)
            samplings.append(Mistral5NanoServeSampling(
                temperature: temperature, topK: topK, topP: topP,
                minP: minP, seed: seed,
                captureLogprobs: captureLogprobs, topLogprobs: topLogprobs))
            prefixMilestones.append(milestones)
        }
        guard promptCounts.reduce(0, +) == totalPrompt else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "Mistral serve prompt counts do not match total")
        }
        var flatTokens: [Int] = []
        flatTokens.reserveCapacity(totalPrompt)
        let chunkCount = (totalPrompt + promptChunkTokens - 1) / promptChunkTokens
        for chunkIndex in 0..<chunkCount {
            let start = chunkIndex * promptChunkTokens
            let count = min(promptChunkTokens, totalPrompt - start)
            var local = [Float](repeating: 0, count: promptChunkTokens)
            if rank == 0, let request {
                let flat = request.prompts.flatMap { $0 }
                for offset in 0..<count {
                    local[offset] = Float(flat[start + offset])
                }
            }
            let localData = local.withUnsafeBytes { Data($0) }
            var gathered = Data(count: worldSize * localData.count)
            try localData.withUnsafeBytes { source in
                try gathered.withUnsafeMutableBytes { destination in
                    guard let src = source.baseAddress,
                        let dst = destination.baseAddress
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "serve prompt gather buffer is nil")
                    }
                    try transport.allGather(
                        local: src, output: dst,
                        chunkBytes: localData.count, layer: 0xFE)
                }
            }
            gathered.withUnsafeBytes { raw in
                for offset in 0..<count {
                    flatTokens.append(Int(
                        raw.loadUnaligned(
                            fromByteOffset: offset * 4, as: Float.self)))
                }
            }
        }
        var prompts: [[Int]] = []
        var cursor = 0
        for count in promptCounts {
            prompts.append(Array(flatTokens[cursor..<(cursor + count)]))
            cursor += count
        }
        return Mistral5NanoServeRequest(
            requestID: Int(rootHeader[1].bitPattern),
            prompts: prompts, maxTokens: maxTokens,
            samplings: samplings, eosID: eosID,
            allowPrefixCache: Int(rootHeader[69].bitPattern) != 0,
            constraintActive: Int(rootHeader[70].bitPattern) != 0,
            prefixMilestones: prefixMilestones)
    }

    // MARK: - Cross-rank fail-closed prefix agreement

    /// All-gathers one `UInt32` per rank (ordered rank 0...worldSize-1).
    public func allGatherUInt32(_ value: UInt32) throws -> [UInt32] {
        var local = value
        var gathered = [UInt32](repeating: 0, count: worldSize)
        try withUnsafeBytes(of: &local) { src in
            try gathered.withUnsafeMutableBytes { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else {
                    throw Mistral5NanoMetalError.invalidBuffer("allGatherUInt32 buffer is nil")
                }
                try transport.allGather(
                    local: s, output: d, chunkBytes: MemoryLayout<UInt32>.size,
                    layer: 0xFE)
            }
        }
        return gathered
    }

    /// All-gathers a boolean and returns true only if every rank supplied true.
    public func allTrue(_ local: Bool) throws -> Bool {
        let values = try allGatherUInt32(local ? 1 : 0)
        return values.allSatisfy { $0 != 0 }
    }

    // MARK: - Phase 2 (`Milestone M4.1`) 4-Slot Continuous Batching Lockstep Control Frame

    public static let maxContinuousSlots = 4

    /// 8-byte trailer piggybacked onto Rank 0's contribution in step `t`'s final sampling `allGatherRaw`
    /// (`V3-IDEA-74`) so steady-state decode steps advance directly into step `t + 1` across all 4 ranks
    /// without a separate 384-byte `broadcastContinuousStep(.decodeStep(...))` ring collective.
    public struct NextStepContinuation: Equatable, Sendable {
        public static let wireMagic: UInt32 = 0x4E58_5431 // "NXT1"
        public static let byteCount: Int = 8

        public let magic: UInt32
        public let continueMask: UInt8
        public let cancelMask: UInt8
        public let pendingAdmitFlag: UInt8
        public let reserved: UInt8

        public init(
            magic: UInt32 = Self.wireMagic,
            continueMask: UInt8,
            cancelMask: UInt8,
            pendingAdmitFlag: UInt8,
            reserved: UInt8 = 0
        ) {
            self.magic = magic
            self.continueMask = continueMask
            self.cancelMask = cancelMask
            self.pendingAdmitFlag = pendingAdmitFlag
            self.reserved = reserved
        }

        public static let none = NextStepContinuation(
            magic: 0,
            continueMask: 0,
            cancelMask: 0,
            pendingAdmitFlag: 0,
            reserved: 0
        )

        @inline(__always)
        public var isValid: Bool {
            magic == Self.wireMagic
        }

        /// Returns `true` iff every active slot in `expectedActiveMask` continues unchanged into step `t + 1`
        /// with zero cancellations and zero newly arrived/due requests (`pendingAdmitFlag == 0`).
        @inline(__always)
        public func canAdvanceSteadyState(expectedActiveMask: UInt8) -> Bool {
            isValid
                && expectedActiveMask != 0
                && continueMask == expectedActiveMask
                && cancelMask == 0
                && pendingAdmitFlag == 0
        }

        @inline(__always)
        public var packedWord1: UInt32 {
            UInt32(continueMask)
                | (UInt32(cancelMask) << 8)
                | (UInt32(pendingAdmitFlag) << 16)
                | (UInt32(reserved) << 24)
        }

        @inline(__always)
        public static func fromWords(_ word0: UInt32, _ word1: UInt32) -> NextStepContinuation {
            NextStepContinuation(
                magic: word0,
                continueMask: UInt8(truncatingIfNeeded: word1),
                cancelMask: UInt8(truncatingIfNeeded: word1 >> 8),
                pendingAdmitFlag: UInt8(truncatingIfNeeded: word1 >> 16),
                reserved: UInt8(truncatingIfNeeded: word1 >> 24)
            )
        }

        @inline(__always)
        public func store(to base: UnsafeMutableRawPointer, byteOffset: Int) {
            base.storeBytes(of: magic, toByteOffset: byteOffset, as: UInt32.self)
            base.storeBytes(of: packedWord1, toByteOffset: byteOffset + 4, as: UInt32.self)
        }

        @inline(__always)
        public static func load(from base: UnsafeRawPointer, byteOffset: Int) -> NextStepContinuation {
            let w0 = base.loadUnaligned(fromByteOffset: byteOffset, as: UInt32.self)
            let w1 = base.loadUnaligned(fromByteOffset: byteOffset + 4, as: UInt32.self)
            return fromWords(w0, w1)
        }
    }

    /// Deterministic per-epoch action broadcast by Rank 0 to Ranks 1–3 for `NanoSessionSlot[0..3]`.
    public enum ContinuousStepAction: Equatable, Sendable {
        /// Shutdown the worker loop cleanly.
        case shutdown
        /// Begin/initialize `slotID` (`0..<4`) with `sampling`, `eosID`, `allowPrefixCache`, and `constraintActive`.
        case acquireSlot(
            slotID: Int,
            requestID: Int,
            eosID: Int,
            allowPrefixCache: Bool,
            constraintActive: Bool,
            sampling: Mistral5NanoServeSampling
        )
        /// Release/reset `slotID` (`0..<4`) when a request hits EOS, `max_tokens`, or client disconnect.
        case releaseSlot(slotID: Int)
        /// Run one chunked or super-chunked prefill step (`tokens.count <= 2048`) on `slotID`.
        case prefillChunk(
            slotID: Int,
            tokens: [Int],
            isFirstChunk: Bool,
            captureSnapshotBeforeLastToken: Bool,
            promoteToDecodeLRU: Bool,
            hasMedia: Bool,
            mediaStartIndex: Int
        )
        /// Capture a pinned prefix snapshot at the current slot cursor (exact end-of-tools / client breakpoint).
        case capturePinnedSnapshot(slotID: Int, ttlSeconds: Double?)
        /// Agree on a single cross-rank prefix restore length for `slotID` against `fullPromptTokens`.
        case restorePrefix(slotID: Int, fullPromptTokens: [Int], proposedTokenCount: Int)
        /// Sample the initial post-prefill token on `slotID` (`stepIndex == 0`).
        case sampleInitial(slotID: Int, stepIndex: Int, cancelSlot: Bool)
        /// Advance one `D`-slot (`activeSlots.count in 1..4`) lockstep batched decode + sampling step!
        /// When `activeSlots.count == 1` and `mtpMaxDrafts > 0`, dispatches `stepSpeculativeMTP` on that slot!
        case decodeStep(
            activeSlots: [Int],
            inputTokens: [Int],
            stepIndices: [Int],
            cancelMask: UInt8,
            mtpMaxDrafts: Int
        )
    }

    private static let continuousHeaderWords = 24 // 96 bytes -> 384 B raw-L2 allGather (< 35 us!)

    /// Broadcasts one `ContinuousStepAction` from Rank 0 (`action != nil`) to Ranks 1–3 (`action == nil`).
    public func broadcastContinuousStep(
        _ action: ContinuousStepAction?
    ) throws -> ContinuousStepAction {
        var hdr = [UInt32](repeating: 0, count: Self.continuousHeaderWords)
        var variableTokens: [Int32] = []

        if rank == 0 {
            guard let action else {
                throw Mistral5NanoMetalError.invalidBuffer("rank 0 must supply a ContinuousStepAction")
            }
            switch action {
            case .shutdown:
                hdr[0] = 0
            case let .acquireSlot(slotID, requestID, eosID, allowPrefixCache, constraintActive, sampling):
                hdr[0] = 1
                hdr[1] = UInt32(clamping: slotID)
                hdr[2] = UInt32(truncatingIfNeeded: requestID)
                hdr[3] = UInt32(bitPattern: Int32(truncatingIfNeeded: eosID))
                hdr[4] = (allowPrefixCache ? 1 : 0) | (constraintActive ? 2 : 0)
                    | (sampling.captureLogprobs ? 4 : 0)
                hdr[5] = sampling.temperature.bitPattern
                hdr[6] = UInt32(bitPattern: Int32(truncatingIfNeeded: sampling.topK ?? -1))
                hdr[7] = sampling.topP.bitPattern
                hdr[8] = sampling.minP.bitPattern
                hdr[9] = UInt32(truncatingIfNeeded: sampling.seed >> 32)
                hdr[10] = UInt32(truncatingIfNeeded: sampling.seed)
                hdr[11] = UInt32(clamping: sampling.topLogprobs)
            case .releaseSlot(let slotID):
                hdr[0] = 2
                hdr[1] = UInt32(clamping: slotID)
            case let .prefillChunk(slotID, tokens, isFirstChunk, captureSnapshot, promoteToDecodeLRU, hasMedia, mediaStartIndex):
                hdr[0] = 3
                hdr[1] = UInt32(clamping: slotID)
                hdr[2] = UInt32(tokens.count)
                hdr[3] = (isFirstChunk ? 1 : 0) | (captureSnapshot ? 2 : 0)
                    | (promoteToDecodeLRU ? 4 : 0) | (hasMedia ? 8 : 0)
                hdr[4] = UInt32(clamping: mediaStartIndex)
                variableTokens = tokens.map { Int32(truncatingIfNeeded: $0) }
            case let .capturePinnedSnapshot(slotID, ttlSeconds):
                hdr[0] = 7
                hdr[1] = UInt32(clamping: slotID)
                // Explicit nil sentinel (`0x7FFF_FFFF_FFFF_FFFF`, canonical quiet NaN never produced by
                // positive finite `Double.bitPattern`) instead of `0xFFFF_FFFF` (`2.12e-314`).
                let bits: UInt64 = ttlSeconds.map { ($0.isFinite && $0 > 0) ? $0.bitPattern : 1.0.bitPattern }
                    ?? 0x7FFF_FFFF_FFFF_FFFF
                hdr[2] = UInt32(truncatingIfNeeded: bits)
                hdr[3] = UInt32(truncatingIfNeeded: bits >> 32)
            case let .restorePrefix(slotID, fullPromptTokens, proposedTokenCount):
                hdr[0] = 4
                hdr[1] = UInt32(clamping: slotID)
                hdr[2] = UInt32(fullPromptTokens.count)
                hdr[3] = UInt32(clamping: proposedTokenCount)
                variableTokens = fullPromptTokens.map { Int32(truncatingIfNeeded: $0) }
            case let .sampleInitial(slotID, stepIndex, cancelSlot):
                hdr[0] = 5
                hdr[1] = UInt32(clamping: slotID)
                hdr[2] = UInt32(truncatingIfNeeded: stepIndex)
                hdr[3] = cancelSlot ? 1 : 0
            case let .decodeStep(activeSlots, inputTokens, stepIndices, cancelMask, mtpMaxDrafts):
                guard !activeSlots.isEmpty,
                    activeSlots.count <= Self.maxContinuousSlots,
                    inputTokens.count == activeSlots.count,
                    stepIndices.count == activeSlots.count
                else {
                    throw Mistral5NanoMetalError.invalidBuffer("invalid continuous decodeStep arrays")
                }
                hdr[0] = 6
                hdr[1] = UInt32(activeSlots.count)
                hdr[2] = UInt32(cancelMask)
                hdr[3] = UInt32(clamping: mtpMaxDrafts)
                for idx in 0..<activeSlots.count {
                    hdr[4 + idx] = UInt32(clamping: activeSlots[idx])
                    hdr[8 + idx] = UInt32(bitPattern: Int32(truncatingIfNeeded: inputTokens[idx]))
                    hdr[12 + idx] = UInt32(truncatingIfNeeded: stepIndices[idx])
                }
            }
        }

        let hdrBytes = Self.continuousHeaderWords * 4
        var gatheredHdr = [UInt32](repeating: 0, count: worldSize * Self.continuousHeaderWords)
        try hdr.withUnsafeBytes { sRaw in
            try gatheredHdr.withUnsafeMutableBytes { rRaw in
                guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                try transport.allGather(local: sBase, output: rBase, chunkBytes: hdrBytes, layer: 0xFE)
            }
        }

        return try Self.decodeContinuousHeader(
            Array(gatheredHdr.prefix(Self.continuousHeaderWords)),
            rank: rank,
            worldSize: worldSize,
            variableTokens: variableTokens,
            gatherVariableSlice: { sendSlice, recvSlice, chunkBytes in
                try sendSlice.withUnsafeBytes { sRaw in
                    try recvSlice.withUnsafeMutableBytes { rRaw in
                        guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                        try self.transport.allGather(local: sBase, output: rBase, chunkBytes: chunkBytes, layer: 0xFE)
                    }
                }
            }
        )
    }

    internal static let maxContinuousVariableTokens = Mistral5NanoModelGeometry.contextLength

    internal static func decodeContinuousHeader(
        _ gatheredHdr: [UInt32],
        rank: Int,
        worldSize: Int,
        variableTokens: [Int32] = [],
        gatherVariableSlice: (([Int32], inout [Int32], Int) throws -> Void)? = nil
    ) throws -> ContinuousStepAction {
        guard gatheredHdr.count >= Self.continuousHeaderWords else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "continuous control header truncated (\(gatheredHdr.count) < \(Self.continuousHeaderWords))")
        }
        let op = gatheredHdr[0]
        switch op {
        case 0:
            return .shutdown
        case 1:
            let slotID = Int(Int32(bitPattern: gatheredHdr[1]))
            guard slotID >= 0, slotID < Self.maxContinuousSlots else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous acquireSlot slotID \(slotID)")
            }
            let reqID = Int(Int32(bitPattern: gatheredHdr[2]))
            let eosID = Int(Int32(bitPattern: gatheredHdr[3]))
            let flags = gatheredHdr[4]
            let temp = Float(bitPattern: gatheredHdr[5])
            let topKRaw = Int32(bitPattern: gatheredHdr[6])
            let topP = Float(bitPattern: gatheredHdr[7])
            let minP = Float(bitPattern: gatheredHdr[8])
            let seed = (UInt64(gatheredHdr[9]) << 32) | UInt64(gatheredHdr[10])
            let topLP = Int(Int32(bitPattern: gatheredHdr[11]))
            guard topLP >= 0, topLP <= 64 else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous topLogprobs \(topLP)")
            }
            let sampling = Mistral5NanoServeSampling(
                temperature: temp,
                topK: topKRaw < 0 ? nil : Int(topKRaw),
                topP: topP,
                minP: minP,
                seed: seed,
                captureLogprobs: (flags & 4) != 0,
                topLogprobs: topLP
            )
            return .acquireSlot(
                slotID: slotID,
                requestID: reqID,
                eosID: eosID,
                allowPrefixCache: (flags & 1) != 0,
                constraintActive: (flags & 2) != 0,
                sampling: sampling
            )
        case 2:
            let slotID = Int(Int32(bitPattern: gatheredHdr[1]))
            guard slotID >= 0, slotID < Self.maxContinuousSlots else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous releaseSlot slotID \(slotID)")
            }
            return .releaseSlot(slotID: slotID)
        case 3, 4:
            let slotID = Int(Int32(bitPattern: gatheredHdr[1]))
            guard slotID >= 0, slotID < Self.maxContinuousSlots else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous op \(op) slotID \(slotID)")
            }
            let rawCount = UInt64(gatheredHdr[2])
            let maxCount: UInt64 = (op == 3)
                ? UInt64(NanoSessionState.superPrefillTokens)
                : UInt64(Self.maxContinuousVariableTokens)
            guard rawCount > 0, rawCount <= maxCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "invalid continuous op \(op) token count \(rawCount) (max \(maxCount))")
            }
            let count = Int(rawCount)
            let flags = gatheredHdr[3]
            var decodedTokens: [Int] = []
            decodedTokens.reserveCapacity(count)
            let chunkCap = 4_096
            var offset = 0
            while offset < count {
                let n = min(chunkCap, count - offset)
                var sendSlice = [Int32](repeating: 0, count: n)
                if rank == 0 {
                    guard offset + n <= variableTokens.count else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "rank 0 variableTokens shorter than header count \(count)")
                    }
                    for i in 0..<n { sendSlice[i] = variableTokens[offset + i] }
                }
                var recvSlice = [Int32](repeating: 0, count: max(1, worldSize) * n)
                if let gatherVariableSlice {
                    try gatherVariableSlice(sendSlice, &recvSlice, n * 4)
                } else {
                    for i in 0..<n { recvSlice[i] = sendSlice[i] }
                }
                for i in 0..<n { decodedTokens.append(Int(recvSlice[i])) }
                offset += n
            }
            if op == 3 {
                let mediaStart = Int(Int32(bitPattern: gatheredHdr[4]))
                guard mediaStart >= 0 else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "invalid continuous prefillChunk mediaStartIndex \(mediaStart)")
                }
                return .prefillChunk(
                    slotID: slotID,
                    tokens: decodedTokens,
                    isFirstChunk: (flags & 1) != 0,
                    captureSnapshotBeforeLastToken: (flags & 2) != 0,
                    promoteToDecodeLRU: (flags & 4) != 0,
                    hasMedia: (flags & 8) != 0,
                    mediaStartIndex: mediaStart
                )
            } else {
                let proposed = Int(Int32(bitPattern: gatheredHdr[3]))
                guard proposed >= 0, proposed <= count else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "invalid continuous restorePrefix proposedTokenCount \(proposed) for prompt count \(count)")
                }
                return .restorePrefix(
                    slotID: slotID, fullPromptTokens: decodedTokens,
                    proposedTokenCount: proposed)
            }
        case 5:
            let slotID = Int(Int32(bitPattern: gatheredHdr[1]))
            guard slotID >= 0, slotID < Self.maxContinuousSlots else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous sampleInitial slotID \(slotID)")
            }
            return .sampleInitial(
                slotID: slotID,
                stepIndex: Int(Int32(bitPattern: gatheredHdr[2])),
                cancelSlot: gatheredHdr[3] != 0
            )
        case 6:
            let dRaw = UInt64(gatheredHdr[1])
            guard dRaw >= 1, dRaw <= UInt64(Self.maxContinuousSlots) else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "invalid continuous decodeStep batch count \(dRaw) (expected 1...\(Self.maxContinuousSlots))")
            }
            let d = Int(dRaw)
            let cancelMask = UInt8(truncatingIfNeeded: gatheredHdr[2])
            let mtpK = Int(Int32(bitPattern: gatheredHdr[3]))
            guard mtpK >= 0, mtpK <= 8 else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous decodeStep mtpMaxDrafts \(mtpK)")
            }
            var slots: [Int] = []
            var toks: [Int] = []
            var steps: [Int] = []
            slots.reserveCapacity(d)
            toks.reserveCapacity(d)
            steps.reserveCapacity(d)
            for i in 0..<d {
                let sID = Int(Int32(bitPattern: gatheredHdr[4 + i]))
                guard sID >= 0, sID < Self.maxContinuousSlots else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "invalid continuous decodeStep slotID \(sID) at index \(i)")
                }
                slots.append(sID)
                toks.append(Int(Int32(bitPattern: gatheredHdr[8 + i])))
                steps.append(Int(Int32(bitPattern: gatheredHdr[12 + i])))
            }
            return .decodeStep(
                activeSlots: slots,
                inputTokens: toks,
                stepIndices: steps,
                cancelMask: cancelMask,
                mtpMaxDrafts: mtpK
            )
        case 7:
            let slotID = Int(Int32(bitPattern: gatheredHdr[1]))
            guard slotID >= 0, slotID < Self.maxContinuousSlots else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid continuous capturePinnedSnapshot slotID \(slotID)")
            }
            let bits = (UInt64(gatheredHdr[3]) << 32) | UInt64(gatheredHdr[2])
            let decodedTTL: Double?
            if bits == 0x7FFF_FFFF_FFFF_FFFF || bits == 0xFFFF_FFFF {
                decodedTTL = nil
            } else {
                let candidate = Double(bitPattern: bits)
                guard candidate.isFinite, candidate > 0 else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "invalid continuous capturePinnedSnapshot ttlSeconds \(candidate)")
                }
                decodedTTL = candidate
            }
            return .capturePinnedSnapshot(
                slotID: slotID,
                ttlSeconds: decodedTTL
            )
        default:
            throw Mistral5NanoMetalError.invalidBuffer("unknown continuous control op \(op)")
        }
    }
}
