import Foundation
import Transport

/// One batched serve request broadcast by rank 0.
public struct Mistral5NanoServeRequest: Sendable {
    public let requestID: Int
    public let prompts: [[Int]]
    public let maxTokens: Int
    public let temperature: Float
    public let topK: Int?
    public let seed: UInt64
    public let eosID: Int

    public init(
        requestID: Int, prompts: [[Int]], maxTokens: Int,
        temperature: Float, topK: Int?, seed: UInt64, eosID: Int
    ) {
        self.requestID = requestID
        self.prompts = prompts
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topK = topK
        self.seed = seed
        self.eosID = eosID
    }
}

/// Rank-0-driven request control over the TB4 ring all-gather. Every rank must
/// call `broadcast` for each header; the workers arrive with an all-zero header
/// and receive rank 0's request. Prompts follow the header in fixed-size
/// all-gather chunks.
public final class Mistral5NanoServeControl: @unchecked Sendable {
    public static let headerWords = 64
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
                request.maxTokens > 0, request.seed <= UInt64(UInt32.max) * 2 + 1
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "serve request exceeds batch header capacity")
            }
            header[0] = 1
            header[1] = Float(bitPattern: UInt32(truncatingIfNeeded: request.requestID))
            header[2] = Float(request.prompts.count)
            header[3] = Float(bitPattern: UInt32(clamping: request.maxTokens))
            header[4] = Float(bitPattern: request.temperature.bitPattern)
            header[5] = Float(bitPattern:
                UInt32(truncatingIfNeeded: request.topK ?? -1))
            header[6] = Float(bitPattern: UInt32(truncatingIfNeeded: request.seed >> 32))
            header[7] = Float(bitPattern: UInt32(truncatingIfNeeded: request.seed))
            header[8] = Float(bitPattern: UInt32(truncatingIfNeeded: request.eosID))
            var total = 0
            for (index, prompt) in request.prompts.enumerated() {
                guard !prompt.isEmpty,
                    prompt.count <= Int(UInt32.max)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "serve prompt must be nonempty and fit UInt32")
                }
                header[9 + index] = Float(bitPattern: UInt32(prompt.count))
                total += prompt.count
            }
            header[17] = Float(bitPattern: UInt32(truncatingIfNeeded: total))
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
        let command = Int(rootHeader[0].bitPattern)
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
        let maxTokens = Int(rootHeader[3].bitPattern)
        let temperature = Float(bitPattern: rootHeader[4].bitPattern)
        let topKRaw = Int32(bitPattern: rootHeader[5].bitPattern)
        let topK = topKRaw < 0 ? nil : Int(topKRaw)
        let seed = UInt64(rootHeader[6].bitPattern) << 32
            | UInt64(rootHeader[7].bitPattern)
        let eosID = Int(rootHeader[8].bitPattern)
        let totalPrompt = Int(rootHeader[17].bitPattern)
        guard totalPrompt > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "Mistral serve prompt is empty")
        }
        var promptCounts: [Int] = []
        for index in 0..<sequenceCount {
            let count = Int(rootHeader[9 + index].bitPattern)
            guard count > 0 else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "Mistral serve prompt count must be positive")
            }
            promptCounts.append(count)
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
            temperature: temperature, topK: topK,
            seed: seed, eosID: eosID)
    }
}
