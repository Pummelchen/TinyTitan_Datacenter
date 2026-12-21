import Foundation
import Transport

/// Per-sequence sampling parameters in a serve request.
public struct Mistral5NanoServeSampling: Sendable {
    public let temperature: Float
    public let topK: Int?
    public let topP: Float
    public let minP: Float
    public let seed: UInt64
    /// Capture the chosen token's log probability and optional top alternatives.
    public let captureLogprobs: Bool
    public let topLogprobs: Int

    public init(
        temperature: Float, topK: Int?, topP: Float = 1,
        minP: Float = 0, seed: UInt64,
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

    public init(
        requestID: Int, prompts: [[Int]], maxTokens: [Int],
        samplings: [Mistral5NanoServeSampling], eosID: Int,
        allowPrefixCache: Bool = true, constraintActive: Bool = false
    ) {
        self.requestID = requestID
        self.prompts = prompts
        self.maxTokens = maxTokens
        self.samplings = samplings
        self.eosID = eosID
        self.allowPrefixCache = allowPrefixCache
        self.constraintActive = constraintActive
    }

    public init(
        requestID: Int, prompts: [[Int]], maxTokens: Int,
        temperature: Float, topK: Int?, seed: UInt64, eosID: Int,
        allowPrefixCache: Bool = true, constraintActive: Bool = false
    ) {
        self.requestID = requestID
        self.prompts = prompts
        self.maxTokens = [Int](repeating: maxTokens, count: prompts.count)
        self.samplings = [Mistral5NanoServeSampling](
            repeating: Mistral5NanoServeSampling(
                temperature: temperature, topK: topK, topP: 1,
                minP: 0, seed: seed),
            count: prompts.count)
        self.eosID = eosID
        self.allowPrefixCache = allowPrefixCache
        self.constraintActive = constraintActive
    }
}

/// Rank-0-driven request control over the TB4 ring all-gather. Every rank must
/// call `broadcast` for each header; the workers arrive with an all-zero header
/// and receive rank 0's request. Prompts follow the header in fixed-size
/// all-gather chunks.
public final class Mistral5NanoServeControl: @unchecked Sendable {
    public static let headerWords = 88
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
        guard totalPrompt > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "Mistral serve prompt is empty")
        }
        var promptCounts: [Int] = []
        var maxTokens: [Int] = []
        var samplings: [Mistral5NanoServeSampling] = []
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
            promptCounts.append(count)
            maxTokens.append(limit)
            samplings.append(Mistral5NanoServeSampling(
                temperature: temperature, topK: topK, topP: topP,
                minP: minP, seed: seed,
                captureLogprobs: captureLogprobs, topLogprobs: topLogprobs))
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
            constraintActive: Int(rootHeader[70].bitPattern) != 0)
    }
}
