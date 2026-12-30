import Darwin
import Foundation
import Core
import Runtime
import Transport
import TB4Net

public struct PipelineQ4RunReport: Codable, Sendable {
    public let rank: Int
    public let streams: Int
    public let microBatch: Int
    public let decodeSteps: Int
    public let warmupSteps: Int
    public let totalTokensCompleted: Int
    public let decodeSeconds: Double
    public let aggregateTokensPerSecond: Double
    public let perStreamTokensPerSecond: Double
    public let cacheHits: UInt64
    public let cacheMisses: UInt64
    public let nvmeSeconds: Double
    public let ringSeconds: Double
    public let cb1Seconds: Double
    public let cb2Seconds: Double
    public let cb3Seconds: Double
    public let lmHeadSeconds: Double
    public let peakPhysicalFootprintBytes: UInt64
    public let swapUsedBytes: UInt64
    public let generatedTokensStream0: [Int]
}

public enum PipelineFullRunnerCLI {
    public static func run(arguments: [String]) throws {
        var rankVal: UInt8?
        var stageDir: String?
        var tpDir: String?
        var promptTokens: [Int] = [100]
        var decodeSteps = 16
        var warmupStepsOverride: Int? = nil
        var streamCount = 1
        var cacheSlots = 960
        var maxSeqLen = 512
        var timeoutSeconds = 60

        var idx = 0
        var seenOptions = Set<String>()
        while idx < arguments.count {
            let option = arguments[idx]
            guard idx + 1 < arguments.count else {
                throw RunModelCLIError.invalidOptionValue(option, "missing value")
            }
            let value = arguments[idx + 1]
            guard seenOptions.insert(option).inserted else {
                throw RunModelCLIError.invalidOptionValue(option, "duplicate option")
            }
            switch option {
            case "--rank":
                guard let raw = UInt8(value), Rank(rawValue: raw) != nil else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...3")
                }
                rankVal = raw
            case "--stage-dir": stageDir = value
            case "--tp-dir": tpDir = value
            case "--prompt-tokens":
                let parts = value.split(separator: ",", omittingEmptySubsequences: false)
                guard !parts.isEmpty else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected comma-separated token ids")
                }
                var parsedTokens: [Int] = []
                parsedTokens.reserveCapacity(parts.count)
                for part in parts {
                    guard let token = Int(part), (0..<248_320).contains(token) else {
                        throw RunModelCLIError.invalidOptionValue(option, "expected comma-separated token ids")
                    }
                    parsedTokens.append(token)
                }
                promptTokens = parsedTokens
            case "--decode-steps":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                decodeSteps = parsed
            case "--warmup":
                guard let parsed = Int(value), parsed >= 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected nonnegative integer")
                }
                warmupStepsOverride = parsed
            case "--streams":
                guard let parsed = Int(value) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected integer")
                }
                streamCount = parsed
            case "--slots":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                cacheSlots = parsed
            case "--max-seq":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                maxSeqLen = parsed
            case "--timeout":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                timeoutSeconds = parsed
            default:
                throw RunModelCLIError.unknownOption(option)
            }
            idx += 2
        }

        guard let rv = rankVal, let rank = Rank(rawValue: rv), let sDir = stageDir, let tDir = tpDir else {
            throw RunModelCLIError.invalidOptionValue(
                "run-pipeline-q4",
                "usage: ttdd run-pipeline-q4 --rank <0..3> --stage-dir <dir> --tp-dir <dir> [--prompt-tokens 100] [--decode-steps 16] [--streams 1|4|8|16] [--slots 960]"
            )
        }
        guard streamCount == 1 || (streamCount >= 4 && streamCount % 4 == 0) else {
            throw RunModelCLIError.invalidOptionValue("--streams", "must be 1 or a multiple of 4")
        }

        let stage = Int(rv)
        let engine = try PipelineStageFullEngine(
            stageDirectory: URL(fileURLWithPath: sDir),
            tpPackageRoot: URL(fileURLWithPath: tDir),
            stage: stage,
            streamCount: streamCount,
            cacheCapacity: cacheSlots,
            maxSeqLen: maxSeqLen
        )

        let digest = Digest.sha256(Data("TTDD-PlanV4-RunPipelineQ4-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: 512 * 1024,
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let report: PipelineQ4RunReport
        if streamCount == 1 {
            report = try runSingleStream(
                engine: engine, ring: ring, stage: stage,
                promptTokens: promptTokens, decodeSteps: decodeSteps
            )
        } else {
            report = try runMultiStream(
                engine: engine, ring: ring, stage: stage,
                promptTokens: promptTokens, decodeSteps: decodeSteps,
                warmupSteps: max(4, warmupStepsOverride ?? 4),
                streamCount: streamCount
            )
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let outData = try encoder.encode(report)
        if let str = String(data: outData, encoding: .utf8) {
            print(str)
        }
    }

    private static func gatherPLE(
        engine: PipelineStageFullEngine,
        ring: BidirectionalRingTransport,
        token: Int,
        previousTokens: [Int],
        layerTag: UInt8
    ) throws -> [Float16] {
        let localHeads = try engine.readLocalPLEHeads(token: token, previousTokens: previousTokens)
        let localBytes = localHeads.count * 2 // 1,280 B
        var gathered = [Float16](repeating: 0, count: localHeads.count * 4) // 2,560 Float16
        try localHeads.withUnsafeBytes { sRaw in
            try gathered.withUnsafeMutableBytes { gRaw in
                guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try ring.allGather(
                    local: sRawBase,
                    output: gRawBase,
                    chunkBytes: localBytes,
                    layer: layerTag
                )
            }
        }
        return gathered
    }

    private static func broadcastTokenID(
        ring: BidirectionalRingTransport,
        stage: Int,
        localToken: Int,
        layerTag: UInt8
    ) throws -> Int {
        var sendVal = Int32(localToken)
        var gathered = [Int32](repeating: 0, count: 4)
        try withUnsafeBytes(of: &sendVal) { sRaw in
            try gathered.withUnsafeMutableBytes { gRaw in
                guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try ring.allGather(local: sRawBase, output: gRawBase, chunkBytes: 4, layer: layerTag)
            }
        }
        return Int(gathered[3]) // Stage 3 owns lm_head argmax
    }

    private static func runSingleStream(
        engine: PipelineStageFullEngine,
        ring: BidirectionalRingTransport,
        stage: Int,
        promptTokens: [Int],
        decodeSteps: Int
    ) throws -> PipelineQ4RunReport {
        let wideBytes = PipelineStageFullEngine.wideDim * 2
        var sendBuf = [Float16](repeating: 0, count: PipelineStageFullEngine.wideDim)
        var recvBuf = [Float16](repeating: 0, count: PipelineStageFullEngine.wideDim)
        var prevTokens: [Int] = []
        var generated: [Int] = []
        var pos = 0

        func stepToken(_ tok: Int) throws -> Int {
            let gatheredPLE = try gatherPLE(engine: engine, ring: ring, token: tok, previousTokens: prevTokens, layerTag: UInt8(pos & 0xFF))
            var curRes = [Float16](repeating: 0, count: PipelineStageFullEngine.wideDim)
            var nextTok = 0

            // Stage 0 -> 1 -> 2 -> 3 serial pipeline for single-stream parity
            for activeStage in 0..<4 {
                if stage == activeStage {
                    let out = try engine.executeStage(
                        streamIndex: 0, token: tok, position: pos,
                        incomingResidual: curRes, gatheredPLE: stage == 0 ? gatheredPLE : nil
                    )
                    sendBuf = out.residual
                    if let nt = out.nextToken { nextTok = nt }
                }
                if activeStage < 3 {
                    try sendBuf.withUnsafeBytes { sRaw in
                        try recvBuf.withUnsafeMutableBytes { rRaw in
                            guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                                throw TransportError.invalidElementCount(0)
                            }
                            try ring.pipelineShift(
                                send: sRawBase, recv: rRawBase,
                                byteCount: wideBytes, layer: UInt8(activeStage)
                            )
                        }
                    }
                    if stage == activeStage + 1 {
                        curRes = recvBuf
                    }
                }
            }
            let syncedNext = try broadcastTokenID(ring: ring, stage: stage, localToken: nextTok, layerTag: UInt8((pos + 128) & 0xFF))
            prevTokens.append(tok)
            pos += 1
            return syncedNext
        }

        // Prefill prompt
        guard let firstToken = promptTokens.first else {
            throw RunModelCLIError.invalidOptionValue(
                "--prompt-tokens", "at least one prompt token is required")
        }
        var nextToken = firstToken
        for (i, tok) in promptTokens.enumerated() {
            let outTok = try stepToken(tok)
            if i == promptTokens.count - 1 {
                nextToken = outTok
                generated.append(outTok)
            }
        }

        // Timed decode
        let t0 = DispatchTime.now().uptimeNanoseconds
        let remainingDecode = max(0, decodeSteps - 1)
        for _ in 0..<remainingDecode {
            if nextToken == 248044 || nextToken == 248045 { break }
            nextToken = try stepToken(nextToken)
            generated.append(nextToken)
        }
        let elapsedSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        let decodedCount = max(1, generated.count - 1)
        let tps = elapsedSec > 0 ? Double(decodedCount) / elapsedSec : 0

        return PipelineQ4RunReport(
            rank: stage,
            streams: 1,
            microBatch: 1,
            decodeSteps: generated.count,
            warmupSteps: 1,
            totalTokensCompleted: decodedCount,
            decodeSeconds: elapsedSec,
            aggregateTokensPerSecond: tps,
            perStreamTokensPerSecond: tps,
            cacheHits: engine.cacheHits,
            cacheMisses: engine.cacheMisses,
            nvmeSeconds: Double(engine.nvmeNanoseconds) / 1e9,
            ringSeconds: 0,
            cb1Seconds: 0,
            cb2Seconds: 0,
            cb3Seconds: 0,
            lmHeadSeconds: 0,
            peakPhysicalFootprintBytes: SessionState.currentPhysicalFootprintBytes(),
            swapUsedBytes: currentSwapUsedBytes(),
            generatedTokensStream0: generated
        )
    }

    private static func runMultiStream(
        engine: PipelineStageFullEngine,
        ring: BidirectionalRingTransport,
        stage: Int,
        promptTokens: [Int],
        decodeSteps: Int,
        warmupSteps: Int,
        streamCount: Int
    ) throws -> PipelineQ4RunReport {
        // 4-stage synchronous pipeline with B = streamCount / 4 concurrent tokens per stage!
        // All 4 nodes execute their 12 layers IN PARALLEL on every step, then do ONE pipelineShift (B * 20 KiB)
        // and ONE PLE allGather (B * 1,280 B).
        let microBatch = streamCount / 4
        let wideDim = PipelineStageFullEngine.wideDim
        let shiftPayloadBytes = microBatch * wideDim * 2

        var sendResiduals = [Float16](repeating: 0, count: microBatch * wideDim)
        var recvResiduals = [Float16](repeating: 0, count: microBatch * wideDim)

        // Track per-stream token history on all ranks so PLE rows match 100% identically.
        // If multiple prompt tokens are supplied, distribute them across streams (Stream 0 always gets promptTokens[0]).
        let seeds = promptTokens.isEmpty ? [100] : promptTokens
        var streamTokens = (0..<streamCount).map { seeds[$0 % seeds.count] }
        var streamPrevTokens = [[Int]](repeating: [], count: streamCount)
        var streamPos = [Int](repeating: 0, count: streamCount)
        var generatedStream0: [Int] = []

        // Each stage `s` at step `t` processes micro-batch group `g = (t - s) mod 4`,
        // corresponding to stream indices `g * B ..< (g + 1) * B`.
        let batchScratch: PipelineStageBatchScratch? =
            microBatch > 1
            ? try PipelineStageBatchScratch(context: engine.context, stage: stage, batchSize: microBatch, maxSeqLen: engine.maxSeqLen)
            : nil
        let totalSteps = warmupSteps + decodeSteps
        var tStart: UInt64 = 0
        var warmupHits: UInt64 = 0
        var warmupMisses: UInt64 = 0
        var warmupNvmeNs: UInt64 = 0
        var warmupCB1Ns: UInt64 = 0
        var warmupCB2Ns: UInt64 = 0
        var warmupCB3Ns: UInt64 = 0
        var warmupLMNs: UInt64 = 0
        var ringNs: UInt64 = 0
        var bcastNs: UInt64 = 0
        var gatherNs: UInt64 = 0
        var shiftNs: UInt64 = 0
        var pleNs: UInt64 = 0
        var layersNs: UInt64 = 0
        let profileEnabled = ProcessInfo.processInfo.environment["TTDD_PP_PROFILE"] == "1"
        var completedTokens = 0

        for step in 0..<totalSteps {
            if step == warmupSteps {
                tStart = DispatchTime.now().uptimeNanoseconds
                warmupHits = engine.cacheHits
                warmupMisses = engine.cacheMisses
                warmupNvmeNs = engine.nvmeNanoseconds
                warmupCB1Ns = engine.cb1Nanoseconds
                warmupCB2Ns = engine.cb2Nanoseconds
                warmupCB3Ns = engine.cb3Nanoseconds
                warmupLMNs = engine.lmHeadNanoseconds
                ringNs = 0
                bcastNs = 0
                gatherNs = 0
                shiftNs = 0
                pleNs = 0
                layersNs = 0
            }
            let myGroup = ((step - stage) % 4 + 4) % 4
            let stage0Group = step % 4

            // 1. Gather PLE heads for the B streams entering Stage 0 on this step (1 ring allGather)
            let tPLE0 = DispatchTime.now().uptimeNanoseconds
            var localPLEBatch: [Float16] = []
            localPLEBatch.reserveCapacity(microBatch * 4 * 160)
            for b in 0..<microBatch {
                let sIdx = stage0Group * microBatch + b
                let heads = try engine.readLocalPLEHeads(token: streamTokens[sIdx], previousTokens: streamPrevTokens[sIdx])
                localPLEBatch.append(contentsOf: heads)
            }
            let pleChunkBytes = microBatch * 4 * 160 * 2
            var gatheredPLEBatch = [Float16](repeating: 0, count: microBatch * 16 * 160)
            try localPLEBatch.withUnsafeBytes { sRaw in
                try gatheredPLEBatch.withUnsafeMutableBytes { gRaw in
                    guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                        throw TransportError.invalidElementCount(0)
                    }
                    try ring.allGather(local: sRawBase, output: gRawBase, chunkBytes: pleChunkBytes, layer: UInt8(step & 0xFF))
                }
            }
            pleNs &+= DispatchTime.now().uptimeNanoseconds - tPLE0

            // 2. Execute all B micro-batch tokens for this stage's 12 layers (ALL 4 NODES IN PARALLEL!)
            // Then run 4-way SHARDED `lm_head` (62,080 rows = 161 MiB per node) IN PARALLEL across all 4 nodes!
            var stage3NextTokens = [Int32](repeating: 0, count: microBatch)
            let maxChunk = 200 * 1024
            var shiftAlreadyDone = false
            var shardedTokensReady = false
            if let scratch = batchScratch {
                let sIndices = (0..<microBatch).map { myGroup * microBatch + $0 }
                let toks = sIndices.map { streamTokens[$0] }
                let poss = sIndices.map { streamPos[$0] }
                let inRes: [[Float16]] =
                    stage == 0
                    ? []
                    : (0..<microBatch).map { b in
                        Array(recvResiduals[(b * wideDim)..<((b + 1) * wideDim)])
                    }
                let ples: [[Float16]]? =
                    stage == 0
                    ? (0..<microBatch).map { b in
                        var assembled: [Float16] = []
                        assembled.reserveCapacity(2560)
                        for r in 0..<4 {
                            let base = (r * microBatch + b) * 640
                            assembled.append(contentsOf: gatheredPLEBatch[base..<(base + 640)])
                        }
                        return assembled
                    } : nil
                let tLay0 = DispatchTime.now().uptimeNanoseconds
                let outRes = try engine.executeStageBatchLayersOnly(
                    scratch: scratch,
                    streamIndices: sIndices,
                    tokens: toks,
                    positions: poss,
                    incomingResiduals: inRes,
                    gatheredPLEs: ples
                )
                let dtLay = DispatchTime.now().uptimeNanoseconds - tLay0
                layersNs &+= dtLay
                if stage != 3 {
                    for b in 0..<microBatch {
                        sendResiduals.replaceSubrange((b * wideDim)..<((b + 1) * wideDim), with: outRes[b])
                    }
                }
                // Stage 3 runs hyper_connection_mixer (~1 ms); broadcast 110 KiB hidden first, then OVERLAP
                // ALL 4 NODES' GPU sharded lm_head (~20 ms) CONCURRENTLY with TB4Net L2 pipelineShiftOpenChain!
                var mixerHidden = [Float16](repeating: 0, count: microBatch * PipelineStageFullEngine.hiddenDim)
                if stage == 3 {
                    mixerHidden = try engine.computeStage3MixerHidden(scratch: scratch, batchSize: microBatch)
                }
                let tRing0 = DispatchTime.now().uptimeNanoseconds
                try mixerHidden.withUnsafeMutableBytes { mRaw in
                    guard let mRawBase = mRaw.baseAddress else {
                        throw TransportError.invalidElementCount(0)
                    }
                    try ring.broadcastFast(
                        root: Rank.three,
                        buffer: mRawBase,
                        byteCount: microBatch * PipelineStageFullEngine.hiddenDim * 2,
                        layer: UInt8((step + 96) & 0xFF)
                    )
                }
                let dtBcast = DispatchTime.now().uptimeNanoseconds - tRing0
                ringNs &+= dtBcast
                bcastNs &+= dtBcast
                if profileEnabled && step >= warmupSteps && step < warmupSteps + 6 {
                    fputs(
                        String(format: "STEP %d r%d lay=%.1fms bcast=%.1fms\n", step, stage, Double(dtLay) / 1e6, Double(dtBcast) / 1e6),
                        stderr)
                }

                // Execute 4-way sharded GPU lm_head cleanly without BPF contention, then gather + shift!
                let localPairs = try engine.computeShardedLMHeadArgmax(scratch: scratch, hiddenFP16: mixerHidden, batchSize: microBatch)

                var localPairBytes = [UInt8](repeating: 0, count: microBatch * 8)
                localPairBytes.withUnsafeMutableBytes { raw in
                    for b in 0..<microBatch {
                        raw.storeBytes(of: localPairs[b].logit, toByteOffset: b * 8, as: Float.self)
                        raw.storeBytes(of: localPairs[b].token, toByteOffset: b * 8 + 4, as: UInt32.self)
                    }
                }
                var allPairBytes = [UInt8](repeating: 0, count: 4 * microBatch * 8)
                let tGather0 = DispatchTime.now().uptimeNanoseconds
                try localPairBytes.withUnsafeBytes { sRaw in
                    try allPairBytes.withUnsafeMutableBytes { gRaw in
                        guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.allGather(local: sRawBase, output: gRawBase, chunkBytes: microBatch * 8, layer: UInt8((step + 128) & 0xFF))
                    }
                }
                let dtGather = DispatchTime.now().uptimeNanoseconds - tGather0
                ringNs &+= dtGather
                gatherNs &+= dtGather

                let tShift0 = DispatchTime.now().uptimeNanoseconds
                try sendResiduals.withUnsafeBytes { sRaw in
                    try recvResiduals.withUnsafeMutableBytes { rRaw in
                        guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        var off = 0
                        var cIdx = 0
                        while off < shiftPayloadBytes {
                            let len = min(maxChunk, shiftPayloadBytes - off)
                            try ring.pipelineShiftOpenChain(
                                send: sRawBase.advanced(by: off),
                                recv: rRawBase.advanced(by: off),
                                byteCount: len,
                                layer: UInt8((step + 64 + cIdx) & 0xFF)
                            )
                            off += len
                            cIdx += 1
                        }
                    }
                }
                let dtShift = DispatchTime.now().uptimeNanoseconds - tShift0
                ringNs &+= dtShift
                shiftNs &+= dtShift

                // Exact global argmax across all 4 shards
                allPairBytes.withUnsafeBytes { raw in
                    for b in 0..<microBatch {
                        var bestVal = -Float.infinity
                        var bestTok: UInt32 = 0
                        for r in 0..<4 {
                            let off = (r * microBatch + b) * 8
                            let v = raw.load(fromByteOffset: off, as: Float.self)
                            let t = raw.load(fromByteOffset: off + 4, as: UInt32.self)
                            if v > bestVal || (v == bestVal && t < bestTok) {
                                bestVal = v
                                bestTok = t
                            }
                        }
                        stage3NextTokens[b] = Int32(bestTok)
                    }
                }
                shiftAlreadyDone = true
                shardedTokensReady = true
            } else {
                for b in 0..<microBatch {
                    let sIdx = myGroup * microBatch + b
                    let inSlice: [Float16]
                    if stage == 0 {
                        inSlice = []
                    } else {
                        inSlice = Array(recvResiduals[(b * wideDim)..<((b + 1) * wideDim)])
                    }
                    let pleSlice: [Float16]?
                    if stage == 0 {
                        var assembled: [Float16] = []
                        assembled.reserveCapacity(2560)
                        for r in 0..<4 {
                            let base = (r * microBatch + b) * 640
                            assembled.append(contentsOf: gatheredPLEBatch[base..<(base + 640)])
                        }
                        pleSlice = assembled
                    } else {
                        pleSlice = nil
                    }
                    let out = try engine.executeStage(
                        streamIndex: sIdx,
                        token: streamTokens[sIdx],
                        position: streamPos[sIdx],
                        incomingResidual: inSlice,
                        gatheredPLE: pleSlice
                    )
                    sendResiduals.replaceSubrange((b * wideDim)..<((b + 1) * wideDim), with: out.residual)
                    if let nt = out.nextToken {
                        stage3NextTokens[b] = Int32(nt)
                    }
                }
            }

            // 3. Chunked 1-hop TB4Net L2 pipelineShiftOpenChain (for stages 0,1,2 — stage 3 overlapped with lm_head!)
            let tRing0 = DispatchTime.now().uptimeNanoseconds
            if !shiftAlreadyDone {
                try sendResiduals.withUnsafeBytes { sRaw in
                    try recvResiduals.withUnsafeMutableBytes { rRaw in
                        guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        var off = 0
                        var cIdx = 0
                        while off < shiftPayloadBytes {
                            let len = min(maxChunk, shiftPayloadBytes - off)
                            try ring.pipelineShiftOpenChain(
                                send: sRawBase.advanced(by: off),
                                recv: rRawBase.advanced(by: off),
                                byteCount: len,
                                layer: UInt8((step + 64 + cIdx) & 0xFF)
                            )
                            off += len
                            cIdx += 1
                        }
                    }
                }
            }

            // 4. Broadcast Stage 3's B newly sampled token IDs (only needed when not already computed via 4-way sharded lm_head)
            var gatheredToks = [Int32](repeating: 0, count: 4 * microBatch)
            if shardedTokensReady {
                for b in 0..<microBatch { gatheredToks[3 * microBatch + b] = stage3NextTokens[b] }
            } else {
                try stage3NextTokens.withUnsafeBytes { sRaw in
                    try gatheredToks.withUnsafeMutableBytes { gRaw in
                        guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.allGather(local: sRawBase, output: gRawBase, chunkBytes: microBatch * 4, layer: UInt8((step + 128) & 0xFF))
                    }
                }
                let dtBcast = DispatchTime.now().uptimeNanoseconds - tRing0
                ringNs &+= dtBcast
                bcastNs &+= dtBcast
            }
            let stage3Group = ((step - 3) % 4 + 4) % 4
            if step >= 3 {
                for b in 0..<microBatch {
                    let sIdx = stage3Group * microBatch + b
                    let nt = Int(gatheredToks[3 * microBatch + b])
                    streamPrevTokens[sIdx].append(streamTokens[sIdx])
                    streamTokens[sIdx] = nt
                    streamPos[sIdx] += 1
                    if sIdx == 0 { generatedStream0.append(nt) }
                }
                if step >= warmupSteps {
                    completedTokens += microBatch
                }
            }
        }

        let elapsedSec = Double(DispatchTime.now().uptimeNanoseconds - tStart) / 1e9
        if profileEnabled {
            fputs(
                String(
                    format: "PROFILE rank=%d total=%.3fs layers=%.3fs bcast=%.3fs gather=%.3fs shift=%.3fs ple=%.3fs\n",
                    stage, elapsedSec, Double(layersNs) / 1e9, Double(bcastNs) / 1e9, Double(gatherNs) / 1e9, Double(shiftNs) / 1e9,
                    Double(pleNs) / 1e9), stderr)
        }
        let aggTPS = elapsedSec > 0 ? Double(completedTokens) / elapsedSec : 0
        let perStreamTPS = aggTPS / Double(streamCount)

        return PipelineQ4RunReport(
            rank: stage,
            streams: streamCount,
            microBatch: microBatch,
            decodeSteps: decodeSteps,
            warmupSteps: warmupSteps,
            totalTokensCompleted: completedTokens,
            decodeSeconds: elapsedSec,
            aggregateTokensPerSecond: aggTPS,
            perStreamTokensPerSecond: perStreamTPS,
            cacheHits: engine.cacheHits - warmupHits,
            cacheMisses: engine.cacheMisses - warmupMisses,
            nvmeSeconds: Double(engine.nvmeNanoseconds - warmupNvmeNs) / 1e9,
            ringSeconds: Double(ringNs) / 1e9,
            cb1Seconds: Double(engine.cb1Nanoseconds - warmupCB1Ns) / 1e9,
            cb2Seconds: Double(engine.cb2Nanoseconds - warmupCB2Ns) / 1e9,
            cb3Seconds: Double(engine.cb3Nanoseconds - warmupCB3Ns) / 1e9,
            lmHeadSeconds: Double(engine.lmHeadNanoseconds - warmupLMNs) / 1e9,
            peakPhysicalFootprintBytes: SessionState.currentPhysicalFootprintBytes(),
            swapUsedBytes: currentSwapUsedBytes(),
            generatedTokensStream0: generatedStream0
        )
    }

    private static func currentSwapUsedBytes() -> UInt64 {
        var xsw = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        if sysctlbyname("vm.swapusage", &xsw, &size, nil, 0) == 0 {
            return xsw.xsu_used
        }
        return 0
    }
}
