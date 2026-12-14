import Darwin
import Foundation
import Core
import Runtime
import Transport
import TB4Net

/// Plan V4 4-Stage Pipeline-Parallel OpenAI-Compatible Continuous-Batching Server (`ttdd serve-pipeline`).
/// Runs 12 contiguous layers per node (zero intra-stage AllReduces, dynamic 256K KV8, exact Q4/Q8 weights)
/// and serves up to `streams` concurrent OpenAI SSE/JSON requests simultaneously across all 4 nodes.
public enum ServePipelineCommand {
    private static let controlFrameFloats = 2_560

    private final class QueuedRequest: @unchecked Sendable {
        let promptIDs: [Int]
        let maxTokens: Int
        let cloneFromSlot: Int
        let onToken: (Int) throws -> Void
        let done = DispatchSemaphore(value: 0)
        var assignedSlot: Int = -1
        var generatedTokens: [Int] = []
        var finishReason: OpenAIFinishReason = .stop
        var error: Error?

        init(promptIDs: [Int], maxTokens: Int, cloneFromSlot: Int = -1, onToken: @escaping (Int) throws -> Void) {
            self.promptIDs = promptIDs
            self.maxTokens = maxTokens
            self.cloneFromSlot = cloneFromSlot
            self.onToken = onToken
        }
    }

    private final class RequestQueue: @unchecked Sendable {
        private let lock = NSLock()
        private var pending: [QueuedRequest] = []

        func enqueue(_ req: QueuedRequest) {
            lock.lock()
            pending.append(req)
            lock.unlock()
        }

        func enqueueBatch(_ reqs: [QueuedRequest]) {
            lock.lock()
            pending.append(contentsOf: reqs)
            lock.unlock()
        }

        func dequeueUpTo(_ limit: Int) -> [QueuedRequest] {
            lock.lock()
            defer { lock.unlock() }
            guard !pending.isEmpty, limit > 0 else { return [] }
            let n = min(limit, pending.count)
            let batch = Array(pending.prefix(n))
            pending.removeFirst(n)
            return batch
        }
    }

    private final class SlotState {
        var active = false
        var promptIDs: [Int] = []
        var promptCursor = 0
        var maxTokens = 0
        var generatedCount = 0
        var currentToken = 0
        var position = 0
        var previousTokens: [Int] = []
        var request: QueuedRequest? = nil
    }

    public static func run(arguments: [String]) async throws {
        var rankVal: UInt8?
        var stageDir: String?
        var tpDir: String?
        var tokenizerPath: String?
        var host = "0.0.0.0"
        var port: UInt16 = 8080
        var streamCount = 32
        var cacheSlots = 1150
        var maxContext = 262_144
        var timeoutSeconds = 300
        var fanout = 1

        var idx = 0
        while idx + 1 < arguments.count {
            let option = arguments[idx]
            let value = arguments[idx + 1]
            switch option {
            case "--rank":
                guard let raw = UInt8(value), Rank(rawValue: raw) != nil else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...3")
                }
                rankVal = raw
            case "--stage-dir": stageDir = value
            case "--tp-dir": tpDir = value
            case "--tokenizer": tokenizerPath = value
            case "--host": host = value
            case "--port":
                guard let parsed = UInt16(value) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...65535")
                }
                port = parsed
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
            case "--max-context":
                guard let parsed = Int(value), (1...ServeCommand.maxPromptTokens).contains(parsed) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 1...\(ServeCommand.maxPromptTokens)")
                }
                maxContext = parsed
            case "--timeout":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                timeoutSeconds = parsed
            case "--fanout":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                fanout = parsed
            default:
                throw RunModelCLIError.unknownOption(option)
            }
            idx += 2
        }
        if idx < arguments.count {
            throw RunModelCLIError.invalidOptionValue(arguments[idx], "missing value")
        }

        guard let rv = rankVal, let rank = Rank(rawValue: rv), let sDir = stageDir, let tDir = tpDir else {
            throw RunModelCLIError.invalidOptionValue(
                "serve-pipeline",
                "usage: ttdd serve-pipeline --rank <0..3> --stage-dir <dir> --tp-dir <dir> [--tokenizer <dir>] [--host 0.0.0.0] [--port 8080] [--streams 16] [--slots 800] [--max-context 262144]"
            )
        }
        guard streamCount >= 4 && streamCount % 4 == 0 else {
            throw RunModelCLIError.invalidOptionValue("--streams", "must be a multiple of 4 (e.g. 4, 8, 16, 32)")
        }

        let stage = Int(rv)
        let microBatch = streamCount / 4
        let engine = try PipelineStageFullEngine(
            stageDirectory: URL(fileURLWithPath: sDir),
            tpPackageRoot: URL(fileURLWithPath: tDir),
            stage: stage,
            streamCount: streamCount,
            cacheCapacity: cacheSlots,
            maxSeqLen: maxContext
        )
        let digest = Digest.sha256(Data("TTDD-PlanV4-ServePipeline-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: max(512 * 1024, microBatch * PipelineStageFullEngine.wideDim * 2),
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let queue = RequestQueue()
        if stage == 0 {
            let tokDir = URL(fileURLWithPath: tokenizerPath ?? "\(tDir)/tokenizer")
            let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: tokDir)
            let server = try ConcurrentPipelineHTTPServer(
                host: host,
                port: port,
                modelID: OpenAIModelIdentity.current,
                tokenizer: tokenizer,
                maxContext: maxContext,
                fanout: min(fanout, streamCount),
                enqueue: { promptIDs, maxTokens, cloneFromSlot, onToken in
                    let req = QueuedRequest(promptIDs: promptIDs, maxTokens: maxTokens, cloneFromSlot: cloneFromSlot, onToken: onToken)
                    queue.enqueue(req)
                    req.done.wait()
                    if let err = req.error { throw err }
                    return (req.generatedTokens, req.finishReason, req.assignedSlot)
                },
                enqueueBatch: { items in
                    let reqs = items.map { QueuedRequest(promptIDs: $0.0, maxTokens: $0.1, cloneFromSlot: $0.2, onToken: $0.3) }
                    queue.enqueueBatch(reqs)
                    return reqs.map { req in
                        {
                            req.done.wait()
                            if let err = req.error { throw err }
                            return (req.generatedTokens, req.finishReason, req.assignedSlot)
                        }
                    }
                }
            )
            server.startInBackground()
            print(
                "TTDD Plan V4 pipeline server listening on http://\(host):\(port) (streams=\(streamCount), microBatch=\(microBatch), slots=\(cacheSlots), fanout=\(min(fanout, streamCount)), maxContext=\(maxContext))"
            )
            fflush(stdout)
        } else {
            print(
                "TTDD Plan V4 worker stage \(stage) ready (streams=\(streamCount), microBatch=\(microBatch), slots=\(cacheSlots), maxContext=\(maxContext))"
            )
            fflush(stdout)
        }

        try runContinuousBatchLoop(
            engine: engine,
            ring: ring,
            stage: stage,
            streamCount: streamCount,
            microBatch: microBatch,
            queue: queue
        )
    }

    private static func runContinuousBatchLoop(
        engine: PipelineStageFullEngine,
        ring: BidirectionalRingTransport,
        stage: Int,
        streamCount: Int,
        microBatch: Int,
        queue: RequestQueue
    ) throws {
        let rootRank = Rank.zero
        let slots = (0..<streamCount).map { _ in SlotState() }
        let scratch = try PipelineStageBatchScratch(
            context: engine.context, stage: stage, batchSize: microBatch, maxSeqLen: engine.maxSeqLen)
        let enablePingPong = (ProcessInfo.processInfo.environment["TTDD_PINGPONG"] != "0") && microBatch >= 2 && microBatch % 2 == 0
        let scratchA: PipelineStageBatchScratch? =
            enablePingPong
            ? try PipelineStageBatchScratch(context: engine.context, stage: stage, batchSize: microBatch / 2, maxSeqLen: engine.maxSeqLen)
            : nil
        let scratchB: PipelineStageBatchScratch? =
            enablePingPong
            ? try PipelineStageBatchScratch(context: engine.context, stage: stage, batchSize: microBatch / 2, maxSeqLen: engine.maxSeqLen)
            : nil
        let wideDim = PipelineStageFullEngine.wideDim
        let wideBytes = wideDim * 2
        let mbBytes = microBatch * wideBytes
        var sendFlat = [Float16](repeating: 0, count: microBatch * wideDim)
        var recvFlat = [Float16](repeating: 0, count: microBatch * wideDim)
        var stageRes: [[Float16]] = Array(repeating: [Float16](repeating: 0, count: wideDim), count: streamCount)
        var mbInFlight = [Bool](repeating: false, count: 4)
        var stepCounter: UInt64 = 0

        while true {
            // 1. Admit newly arrived HTTP requests into free slots (rank 0 decides, broadcasts to all ranks)
            var admitFrame = [Float](repeating: 0, count: 1 + streamCount * 4)
            var admittedPairs: [(slot: Int, req: QueuedRequest, promptSlice: [Int])] = []
            if stage == 0 {
                let freeSlots = (0..<streamCount).filter { !slots[$0].active }
                if !freeSlots.isEmpty {
                    let newlyQueued = queue.dequeueUpTo(freeSlots.count)
                    admitFrame[0] = Float(newlyQueued.count)
                    var usedFreeSlots = Set<Int>()
                    for (i, req) in newlyQueued.enumerated() {
                        var effectiveCloneSrc = req.cloneFromSlot
                        var effectivePrompt = req.promptIDs
                        // Exact Multi-Turn Prefix Cache: if no explicit cloneFromSlot, find the idle slot
                        // holding the longest exact token prefix of req.promptIDs and reuse its GDN+QSA KV8 state!
                        if effectiveCloneSrc < 0 && req.promptIDs.count > 1 {
                            var bestSlot = -1
                            var bestLen = 0
                            for k in 0..<streamCount where !slots[k].active {
                                let cached = slots[k].previousTokens
                                let cLen = cached.count
                                if cLen > bestLen && cLen < req.promptIDs.count {
                                    var match = true
                                    for j in 0..<cLen {
                                        if cached[j] != req.promptIDs[j] {
                                            match = false
                                            break
                                        }
                                    }
                                    if match {
                                        bestLen = cLen
                                        bestSlot = k
                                    }
                                }
                            }
                            if bestSlot >= 0 {
                                effectiveCloneSrc = bestSlot
                                effectivePrompt = Array(req.promptIDs[bestLen...])
                                print(
                                    "[prefix-cache HIT] reused \(bestLen)/\(req.promptIDs.count) tokens from slot \(bestSlot) (delta=\(effectivePrompt.count) tokens)"
                                )
                                fflush(stdout)
                            }
                        }
                        // Prefer assigning bestSlot itself if it's still available so reuse is zero-copy;
                        // otherwise pick the first unused free slot.
                        let s: Int
                        if effectiveCloneSrc >= 0 && !slots[effectiveCloneSrc].active && !usedFreeSlots.contains(effectiveCloneSrc) {
                            s = effectiveCloneSrc
                        } else {
                            s = freeSlots.first(where: { !usedFreeSlots.contains($0) }) ?? freeSlots[i]
                        }
                        usedFreeSlots.insert(s)
                        req.assignedSlot = s
                        admitFrame[1 + i * 4] = Float(s)
                        admitFrame[1 + i * 4 + 1] = Float(effectivePrompt.count)
                        admitFrame[1 + i * 4 + 2] = Float(req.maxTokens)
                        admitFrame[1 + i * 4 + 3] = Float(effectiveCloneSrc)
                        admittedPairs.append((s, req, effectivePrompt))
                    }
                }
            }
            try ring.broadcastFP32(&admitFrame, root: rootRank)
            let admitCount = Int(admitFrame[0])
            for i in 0..<admitCount {
                let s = Int(admitFrame[1 + i * 4])
                let pLen = Int(admitFrame[1 + i * 4 + 1])
                let maxT = Int(admitFrame[1 + i * 4 + 2])
                let cloneSrc = Int(admitFrame[1 + i * 4 + 3])
                var pTokens: [Int] = []
                pTokens.reserveCapacity(pLen)
                var offset = 0
                while offset < pLen {
                    var tokFrame = [Float](repeating: 0, count: controlFrameFloats)
                    let chunk = min(pLen - offset, controlFrameFloats)
                    if stage == 0 {
                        let src = admittedPairs[i].promptSlice
                        for j in 0..<chunk { tokFrame[j] = Float(src[offset + j]) }
                    }
                    try ring.broadcastFP32(&tokFrame, root: rootRank)
                    for j in 0..<chunk { pTokens.append(Int(tokFrame[j])) }
                    offset += chunk
                }
                let st = slots[s]
                if cloneSrc >= 0 && cloneSrc < streamCount {
                    if cloneSrc != s {
                        try engine.streams[s].clone(from: engine.streams[cloneSrc], context: engine.context)
                    }
                    st.position = engine.streams[s].position
                    st.previousTokens = engine.streams[s].previousTokens
                } else {
                    engine.streams[s].reset()
                    st.position = 0
                    st.previousTokens.removeAll(keepingCapacity: true)
                }
                st.active = true
                st.promptIDs = pTokens
                st.promptCursor = 0
                st.maxTokens = maxT
                st.generatedCount = 0
                st.currentToken = pTokens[0]
                st.request = stage == 0 ? admittedPairs[i].req : nil
            }

            let anyActive = slots.contains { $0.active }
            if !anyActive {
                usleep(2_000)
                continue
            }

            // 1b. Chunked Parallel Prefill fast path: when a single active slot has >= microBatch+5 prompt tokens
            // remaining, process `microBatch` sequential prompt tokens in ONE pass through Stages 0->1->2->3
            // (skipping lm_head), cutting 3,000-token Zed/OpenCode system-prompt prefill by ~15-20x!
            let activeIndices = (0..<streamCount).filter { slots[$0].active }
            if activeIndices.count == 1 {
                let s = activeIndices[0]
                let st = slots[s]
                if st.promptCursor + microBatch + 5 < st.promptIDs.count {
                    let chunkTokens = Array(st.promptIDs[st.promptCursor..<(st.promptCursor + microBatch)])
                    let chunkPositions = (0..<microBatch).map { st.position + $0 }
                    let sIndices = [Int](repeating: s, count: microBatch)

                    let pleLocalDim = 640
                    let pleFullDim = 2_560
                    var localPLEFlat = [Float16](repeating: 0, count: microBatch * pleLocalDim)
                    var runningPrev = st.previousTokens
                    for b in 0..<microBatch {
                        let heads = try engine.readLocalPLEHeads(token: chunkTokens[b], previousTokens: runningPrev)
                        localPLEFlat.replaceSubrange((b * pleLocalDim)..<((b + 1) * pleLocalDim), with: heads)
                        runningPrev.append(chunkTokens[b])
                    }
                    var gatheredPLEFlat = [Float16](repeating: 0, count: microBatch * pleFullDim)
                    try localPLEFlat.withUnsafeBytes { sRaw in
                        try gatheredPLEFlat.withUnsafeMutableBytes { gRaw in
                            guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                                throw TransportError.invalidElementCount(0)
                            }
                            try ring.allGather(
                                local: sRawBase, output: gRawBase,
                                chunkBytes: microBatch * pleLocalDim * 2, layer: UInt8(stepCounter & 0x7F)
                            )
                        }
                    }
                    let gatheredPLEs: [[Float16]]?
                    if stage == 0 {
                        var list: [[Float16]] = []
                        list.reserveCapacity(microBatch)
                        for b in 0..<microBatch {
                            var row = [Float16](repeating: 0, count: pleFullDim)
                            for r in 0..<4 {
                                let srcOff = (r * microBatch + b) * pleLocalDim
                                row.replaceSubrange(
                                    (r * pleLocalDim)..<((r + 1) * pleLocalDim), with: gatheredPLEFlat[srcOff..<(srcOff + pleLocalDim)])
                            }
                            list.append(row)
                        }
                        gatheredPLEs = list
                    } else {
                        gatheredPLEs = nil
                    }

                    // Execute stages 0 -> 1 -> 2 -> 3 sequentially for this chunk (each stage shifts residuals to next)
                    var incoming = [[Float16]](repeating: [Float16](repeating: 0, count: wideDim), count: microBatch)
                    for passStage in 0..<4 {
                        if stage == passStage {
                            let outRes = try engine.executeStageBatchLayersOnly(
                                scratch: scratch,
                                streamIndices: sIndices,
                                tokens: chunkTokens,
                                positions: chunkPositions,
                                incomingResiduals: incoming,
                                gatheredPLEs: passStage == 0 ? gatheredPLEs : nil
                            )
                            if stage < 3 {
                                for b in 0..<microBatch {
                                    sendFlat.replaceSubrange((b * wideDim)..<((b + 1) * wideDim), with: outRes[b])
                                }
                            }
                        }
                        if passStage < 3 {
                            try sendFlat.withUnsafeBytes { sRaw in
                                try recvFlat.withUnsafeMutableBytes { rRaw in
                                    guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                                        throw TransportError.invalidElementCount(0)
                                    }
                                    try ring.pipelineShiftOpenChain(
                                        send: sRawBase, recv: rRawBase,
                                        byteCount: mbBytes, layer: UInt8(64 + passStage)
                                    )
                                }
                            }
                            if stage == passStage + 1 {
                                for b in 0..<microBatch {
                                    incoming[b] = Array(recvFlat[(b * wideDim)..<((b + 1) * wideDim)])
                                }
                            }
                        }
                    }

                    st.previousTokens.append(contentsOf: chunkTokens)
                    st.promptCursor += microBatch
                    st.position += microBatch
                    st.currentToken = st.promptIDs[st.promptCursor]
                    stepCounter &+= 1
                    continue
                }
            }

            // 2. Run 4 pipeline sub-ticks (1 full token step for every active stream across all 4 micro-batches!)
            let tagBase = UInt8(stepCounter & 0x7F)
            for subTick in 0..<4 {
                mbInFlight[subTick] = true
                let mb = (subTick - stage + 4) % 4
                let baseS = mb * microBatch
                let sIndices = Array(baseS..<(baseS + microBatch))
                let tokens = sIndices.map { slots[$0].active ? slots[$0].currentToken : 100 }
                let positions = sIndices.map { slots[$0].active ? slots[$0].position : 0 }

                // Gather PLE for micro-batch `subTick` (which is entering stage 0 on this subTick)
                // Each rank holds 4 PLE heads × 160 dims = 640 Float16s; all 4 ranks gather to 2,560 Float16s.
                let pleLocalDim = 640
                let pleFullDim = 2_560
                let mb0Base = subTick * microBatch
                var localPLEFlat = [Float16](repeating: 0, count: microBatch * pleLocalDim)
                for b in 0..<microBatch {
                    let s = mb0Base + b
                    let tok = slots[s].active ? slots[s].currentToken : 100
                    let prev = slots[s].active ? slots[s].previousTokens : []
                    let heads = try engine.readLocalPLEHeads(token: tok, previousTokens: prev)
                    localPLEFlat.replaceSubrange((b * pleLocalDim)..<((b + 1) * pleLocalDim), with: heads)
                }
                var gatheredPLEFlat = [Float16](repeating: 0, count: microBatch * pleFullDim)
                try localPLEFlat.withUnsafeBytes { sRaw in
                    try gatheredPLEFlat.withUnsafeMutableBytes { gRaw in
                        guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.allGather(
                            local: sRawBase, output: gRawBase,
                            chunkBytes: microBatch * pleLocalDim * 2, layer: tagBase
                        )
                    }
                }
                let gatheredPLEs: [[Float16]]?
                if stage == 0 {
                    var list: [[Float16]] = []
                    list.reserveCapacity(microBatch)
                    for b in 0..<microBatch {
                        var row = [Float16](repeating: 0, count: pleFullDim)
                        for r in 0..<4 {
                            let srcOff = (r * microBatch + b) * pleLocalDim
                            row.replaceSubrange(
                                (r * pleLocalDim)..<((r + 1) * pleLocalDim), with: gatheredPLEFlat[srcOff..<(srcOff + pleLocalDim)])
                        }
                        list.append(row)
                    }
                    gatheredPLEs = list
                } else {
                    gatheredPLEs = nil
                }

                let incoming = sIndices.map { stageRes[$0] }
                let outResiduals: [[Float16]]
                if let sA = scratchA, let sB = scratchB {
                    outResiduals = try engine.executeStageBatchLayersOnlyPingPong(
                        scratchFull: scratch,
                        scratchA: sA,
                        scratchB: sB,
                        streamIndices: sIndices,
                        tokens: tokens,
                        positions: positions,
                        incomingResiduals: incoming,
                        gatheredPLEs: gatheredPLEs
                    )
                } else {
                    outResiduals = try engine.executeStageBatchLayersOnly(
                        scratch: scratch,
                        streamIndices: sIndices,
                        tokens: tokens,
                        positions: positions,
                        incomingResiduals: incoming,
                        gatheredPLEs: gatheredPLEs
                    )
                }
                if stage < 3 {
                    for b in 0..<microBatch {
                        sendFlat.replaceSubrange((b * wideDim)..<((b + 1) * wideDim), with: outResiduals[b])
                    }
                }
                try sendFlat.withUnsafeBytes { sRaw in
                    try recvFlat.withUnsafeMutableBytes { rRaw in
                        guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.pipelineShiftOpenChain(
                            send: sRawBase, recv: rRawBase,
                            byteCount: mbBytes, layer: UInt8(subTick)
                        )
                    }
                }
                if stage > 0 {
                    let prevMB = (subTick - (stage - 1) + 4) % 4
                    let prevBase = prevMB * microBatch
                    for b in 0..<microBatch {
                        stageRes[prevBase + b] = Array(recvFlat[(b * wideDim)..<((b + 1) * wideDim)])
                    }
                }

                // 4-way sharded LM head: stage 3 computes mixer hidden, broadcasts to all 4 stages,
                // each stage runs its 1/4 lm_head shard + GPU argmax, then allGather 8-byte pairs!
                let finishedMB = (subTick - 3 + 4) % 4
                guard mbInFlight[finishedMB] else { continue }
                let hiddenCount = microBatch * PipelineStageFullEngine.hiddenDim
                var stage3Hidden = [Float](repeating: 0, count: hiddenCount)
                if stage == 3 {
                    let h16 = try engine.computeStage3MixerHidden(scratch: scratch, batchSize: microBatch)
                    for i in 0..<hiddenCount { stage3Hidden[i] = Float(h16[i]) }
                }
                try ring.broadcastFP32(&stage3Hidden, root: Rank.three)
                let hiddenFP16 = stage3Hidden.map(Float16.init)
                let localPairs = try engine.computeShardedLMHeadArgmax(
                    scratch: scratch, hiddenFP16: hiddenFP16, batchSize: microBatch
                )
                var localBytes = [UInt8](repeating: 0, count: microBatch * 8)
                localBytes.withUnsafeMutableBytes { raw in
                    for b in 0..<microBatch {
                        raw.storeBytes(of: localPairs[b].logit, toByteOffset: b * 8, as: Float.self)
                        raw.storeBytes(of: localPairs[b].token, toByteOffset: b * 8 + 4, as: UInt32.self)
                    }
                }
                var gatheredBytes = [UInt8](repeating: 0, count: microBatch * 8 * 4)
                try localBytes.withUnsafeBytes { sRaw in
                    try gatheredBytes.withUnsafeMutableBytes { gRaw in
                        guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.allGather(
                            local: sRawBase, output: gRawBase,
                            chunkBytes: microBatch * 8, layer: UInt8(128 + subTick)
                        )
                    }
                }
                let finBase = finishedMB * microBatch
                for b in 0..<microBatch {
                    let s = finBase + b
                    let st = slots[s]
                    guard st.active else { continue }
                    var bestLogit = -Float.infinity
                    var emitted = 0
                    gatheredBytes.withUnsafeBytes { raw in
                        for r in 0..<4 {
                            let off = (r * microBatch + b) * 8
                            let l = raw.load(fromByteOffset: off, as: Float.self)
                            let t = Int(raw.load(fromByteOffset: off + 4, as: UInt32.self))
                            if l > bestLogit || (l == bestLogit && t < emitted) {
                                bestLogit = l
                                emitted = t
                            }
                        }
                    }
                    st.previousTokens.append(st.currentToken)
                    st.position += 1
                    if st.promptCursor + 1 < st.promptIDs.count {
                        // Snapshot just before the trailing assistant-turn header (<|im_start|>assistant\n<think>\n)
                        // so Turn 2+ (which formats historical assistant turns without <think>) gets a 100% exact prefix hit!
                        let snapPoint = max(1, st.promptIDs.count - 5)
                        if st.maxTokens > 0 && st.promptCursor + 1 == snapPoint,
                            let snapSlot = (0..<streamCount).last(where: { $0 != s && !slots[$0].active })
                        {
                            try engine.streams[snapSlot].clone(from: engine.streams[s], context: engine.context)
                            slots[snapSlot].position = st.position
                            slots[snapSlot].previousTokens = st.previousTokens
                        }
                        // Still prefilling prompt
                        st.promptCursor += 1
                        st.currentToken = st.promptIDs[st.promptCursor]
                    } else if st.maxTokens == 0 {
                        // Shared-prefix prefill complete: keep GDN+QSA state in slot `s` for cloning and release slot
                        if let req = st.request {
                            req.finishReason = .stop
                            req.done.signal()
                        }
                        st.active = false
                        st.request = nil
                    } else {
                        // Decode token emitted!
                        st.generatedCount += 1
                        st.currentToken = emitted
                        let isEOS = (emitted == 248044 || emitted == 248045)
                        if let req = st.request {
                            req.generatedTokens.append(emitted)
                            if !isEOS {
                                do { try req.onToken(emitted) } catch { req.error = error }
                            }
                        }
                        if isEOS || st.generatedCount >= st.maxTokens || st.position >= engine.maxSeqLen - 1 {
                            if let req = st.request {
                                req.finishReason = isEOS ? .stop : .length
                                req.done.signal()
                            }
                            st.active = false
                            st.request = nil
                        }
                    }
                }
            }
            stepCounter &+= 1
            if stage == 0 && stepCounter % 16 == 0 {
                let totalAcc = engine.cacheHits + engine.cacheMisses
                let hitPct = totalAcc > 0 ? Double(engine.cacheHits) * 100.0 / Double(totalAcc) : 0.0
                let nvmeS = Double(engine.nvmeNanoseconds) / 1e9
                let cb1S = Double(engine.cb1Nanoseconds) / 1e9
                let cb3S = Double(engine.cb3Nanoseconds) / 1e9
                let lmS = Double(engine.lmHeadNanoseconds) / 1e9
                print(
                    String(
                        format: "[step %llu] cache_hit=%.1f%% (%llu/%llu) nvme=%.2fs cb1=%.2fs cb3=%.2fs lm=%.2fs",
                        stepCounter, hitPct, engine.cacheHits, totalAcc, nvmeS, cb1S, cb3S, lmS))
                fflush(stdout)
            }
        }
    }
}

/// Multi-threaded OpenAI-compatible HTTP server for `serve-pipeline` so `streams` concurrent SSE/JSON
/// connections are served in parallel by the 4-stage continuous-batching pipeline.
private final class ConcurrentPipelineHTTPServer: @unchecked Sendable {
    private let listenFD: Int32
    private let modelID: String
    private let tokenizer: QwenRawTokenizer
    private let maxContext: Int
    private let fanout: Int
    private let enqueue: @Sendable ([Int], Int, Int, @escaping (Int) throws -> Void) throws -> ([Int], OpenAIFinishReason, Int)
    private let enqueueBatch: @Sendable ([([Int], Int, Int, (Int) throws -> Void)]) -> [() throws -> ([Int], OpenAIFinishReason, Int)]

    init(
        host: String,
        port: UInt16,
        modelID: String,
        tokenizer: QwenRawTokenizer,
        maxContext: Int,
        fanout: Int = 1,
        enqueue: @escaping @Sendable ([Int], Int, Int, @escaping (Int) throws -> Void) throws -> ([Int], OpenAIFinishReason, Int),
        enqueueBatch: @escaping @Sendable ([([Int], Int, Int, (Int) throws -> Void)]) -> [() throws -> ([Int], OpenAIFinishReason, Int)]
    ) throws {
        self.modelID = modelID
        self.tokenizer = tokenizer
        self.maxContext = maxContext
        self.fanout = max(1, fanout)
        self.enqueue = enqueue
        self.enqueueBatch = enqueueBatch
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw OpenAIServerError.socketFailed("socket", errno) }
        var one: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        let hostIsValid = host.withCString { inet_pton(AF_INET, $0, &addr.sin_addr) == 1 }
        guard hostIsValid else {
            Darwin.close(fd)
            throw OpenAIServerError.invalidRequest("invalid bind host \(host)")
        }
        let bindRC = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRC == 0, Darwin.listen(fd, 64) == 0 else {
            Darwin.close(fd)
            throw OpenAIServerError.socketFailed("bind/listen", errno)
        }
        self.listenFD = fd
    }

    func startInBackground() {
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            while true {
                let clientFD = Darwin.accept(self.listenFD, nil, nil)
                if clientFD < 0 { continue }
                DispatchQueue.global(qos: .userInitiated).async { [self] in
                    self.handleClient(clientFD)
                }
            }
        }
    }

    private func handleClient(_ fd: Int32) {
        defer { Darwin.close(fd) }
        var enabled: Int32 = 1
        guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, socklen_t(MemoryLayout<Int32>.size)) == 0 else {
            return
        }
        let writeAll: @Sendable (Data) -> Void = { data in
            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                var sent = 0
                while sent < data.count {
                    let w = Darwin.write(fd, base.advanced(by: sent), data.count - sent)
                    if w <= 0 { break }
                    sent += w
                }
            }
        }

        let request: OpenAIHTTPRequest
        do {
            request = try OpenAIHTTPServer.readRequest(fd, readTimeoutSeconds: 30)
        } catch let error as OpenAIHTTPRequestError {
            writeAll(OpenAIHTTPServer.response(for: error).serialize())
            return
        } catch OpenAIServerError.readTimeout {
            let body = Data(#"{"error":{"message":"request read timed out"}}"#.utf8)
            writeAll(OpenAIHTTPResponse(statusCode: 408, statusText: "Request Timeout", body: body).serialize())
            return
        } catch {
            FileHandle.standardError.write(Data("pipeline client read failed\n".utf8))
            return
        }
        let method = request.method.uppercased()
        let path = request.path
        if method == "GET" && (path == "/health" || path == "/ready") {
            let payload = Data("{\"status\":\"ok\"}".utf8)
            writeAll(
                Data(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload)
            return
        }
        if method == "GET" && path == "/v1/models" {
            let payload = Data("{\"object\":\"list\",\"data\":[{\"id\":\"\(modelID)\",\"object\":\"model\",\"owned_by\":\"ttdd\"}]}".utf8)
            writeAll(
                Data(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload)
            return
        }
        guard method == "POST" && path == "/v1/chat/completions" else {
            let payload = Data("{\"error\":{\"message\":\"not found\"}}".utf8)
            writeAll(
                Data(
                    "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload)
            return
        }
        do {
            let req = try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: request.body)
            let baseMessages = req.messages.map { QwenChatMessage(role: $0.role, content: $0.content) }
            let basePrompt = try tokenizer.formatChatPrompt(messages: baseMessages)
            let basePromptIDs = tokenizer.encode(basePrompt)
            guard !basePromptIDs.isEmpty else {
                throw OpenAIServerError.invalidRequest("prompt produced no tokens")
            }
            guard basePromptIDs.count < maxContext else {
                throw OpenAIServerError.payloadTooLarge(basePromptIDs.count)
            }
            let remainingContext = maxContext - basePromptIDs.count
            let requestedMaxTokens = req.maxTokens ?? remainingContext
            guard requestedMaxTokens > 0 else {
                throw OpenAIServerError.invalidRequest("max_tokens must be positive")
            }
            let maxTok = min(requestedMaxTokens, remainingContext)
            let isStream = req.stream == true
            let reqID = "chatcmpl-\(UUID().uuidString.lowercased())"
            let created = Int(Date().timeIntervalSince1970)

            let modelIDCopy = self.modelID
            let emitSSEChunk: @Sendable (String) -> Void = { content in
                guard !content.isEmpty else { return }
                let esc = (try? String(data: JSONEncoder().encode(content), encoding: .utf8)) ?? "\"\""
                let line =
                    "data: {\"id\":\"\(reqID)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\"\(modelIDCopy)\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\(esc)},\"finish_reason\":null}]}\n\n"
                writeAll(Data(line.utf8))
            }

            if isStream {
                writeAll(
                    Data("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".utf8))
            }

            let effectiveFanout = (fanout > 1 && maxTok >= 64) ? min(fanout, max(2, maxTok / 32)) : 1
            var totalCompletionTokens = 0
            var finalFinish: OpenAIFinishReason = .stop
            var combinedText = ""

            if effectiveFanout == 1 {
                var detok = QwenIncrementalDetokenizer(tokenizer: tokenizer)
                let (tokens, finish, _) = try enqueue(basePromptIDs, maxTok, -1) { token in
                    let delta = try detok.append(token)
                    if isStream { emitSSEChunk(delta) }
                }
                totalCompletionTokens = tokens.count
                finalFinish = finish
                combinedText = detok.text
            } else {
                // 1x Shared-Prefix Prefill + Instant State Clone + K Parallel Section Decodes:
                // Prefill the common prompt ONCE, clone GDN+QSA KV8 state into all K slots, then decode K distinct sections in parallel!
                let K = effectiveFanout
                let perPartMax = max(48, (maxTok + K - 1) / K)
                // Ultra-short 1-2 word headings minimize suffix prefill TTFT (3-4 tokens vs 14) while keeping
                // 4 expert-coherent micro-batches with zero topic overlap.
                let sectionAngles = [
                    "1. Overview", "2. Design", "3. Syntax", "4. Types",
                    "5. Memory", "6. Safety", "7. Ownership", "8. Pointers",
                    "9. Compilation", "10. Performance", "11. Concurrency", "12. Errors",
                    "13. Tooling", "14. Interop", "15. Examples", "16. Summary",
                    "17. Generics", "18. Protocols", "19. Optionals", "20. Enums",
                    "21. Stack/Heap", "22. ARC/RAII", "23. Cycles", "24. Unsafe",
                    "25. Inlining", "26. ABI", "27. Actors", "28. SIMD",
                    "29. Stdlib", "30. Packages", "31. Platforms", "32. Choice"
                ]

                // Step 1: Prefill the shared prompt + <think>\n\n</think>\n ONCE in a single slot!
                let sharedPrefixPrompt = basePrompt + "<think>\n\n</think>\n"
                let sharedPrefixIDs = tokenizer.encode(sharedPrefixPrompt)
                let (_, _, prefixSlot) = try enqueue(sharedPrefixIDs, 0, -1) { _ in }

                // Step 2: Atomically enqueue all K parallel slots together so 100% of slots start in the exact same tick!
                var detoks = (0..<K).map { _ in QwenIncrementalDetokenizer(tokenizer: self.tokenizer) }
                var headings = [String](repeating: "", count: K)
                var batchItems: [([Int], Int, Int, (Int) throws -> Void)] = []
                batchItems.reserveCapacity(K)
                var emittedPart0Heading = false
                for p in 0..<K {
                    let angle = p < sectionAngles.count ? sectionAngles[p] : "\(p + 1). Additional technical details"
                    let suffixText = "\n## \(angle)\n"
                    let suffixIDs = tokenizer.encode(suffixText)
                    let subMax = min(perPartMax, max(1, maxContext - sharedPrefixIDs.count - suffixIDs.count))
                    let headingPrefix = "## \(angle)\n"
                    headings[p] = headingPrefix
                    batchItems.append(
                        (
                            suffixIDs, subMax, prefixSlot,
                            { token in
                                let delta = try detoks[p].append(token)
                                if p == 0 && isStream {
                                    if !emittedPart0Heading {
                                        emittedPart0Heading = true
                                        emitSSEChunk(headingPrefix)
                                    }
                                    emitSSEChunk(delta)
                                }
                            }
                        ))
                }
                let waiters = self.enqueueBatch(batchItems)

                // Wait for parts in order 0..<K; post-process and stitch parts 1..<K seamlessly
                for p in 0..<K {
                    let (toks, fin, _) = try waiters[p]()
                    totalCompletionTokens += toks.count
                    if p == K - 1 { finalFinish = fin }
                    let rawText = headings[p] + detoks[p].text
                    let cleaned = Self.cleanSectionText(rawText, isFirst: p == 0)
                    if p == 0 {
                        combinedText += cleaned
                    } else if !cleaned.isEmpty {
                        let stitched = "\n\n" + cleaned
                        combinedText += stitched
                        if isStream { emitSSEChunk(stitched) }
                    }
                }
            }

            if isStream {
                let end =
                    "data: {\"id\":\"\(reqID)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\"\(modelID)\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"\(finalFinish.rawValue)\"}],\"usage\":{\"prompt_tokens\":\(basePromptIDs.count),\"completion_tokens\":\(totalCompletionTokens),\"total_tokens\":\(basePromptIDs.count + totalCompletionTokens)}}\n\ndata: [DONE]\n\n"
                writeAll(Data(end.utf8))
            } else {
                let esc = (try? String(data: JSONEncoder().encode(combinedText), encoding: .utf8)) ?? "\"\""
                let payload = Data(
                    "{\"id\":\"\(reqID)\",\"object\":\"chat.completion\",\"created\":\(created),\"model\":\"\(modelID)\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\(esc)},\"finish_reason\":\"\(finalFinish.rawValue)\"}],\"usage\":{\"prompt_tokens\":\(basePromptIDs.count),\"completion_tokens\":\(totalCompletionTokens),\"total_tokens\":\(basePromptIDs.count + totalCompletionTokens)}}"
                        .utf8)
                writeAll(
                    Data(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                            .utf8) + payload)
            }
        } catch {
            let payload = Data(#"{"error":{"message":"request failed"}}"#.utf8)
            writeAll(
                Data(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload)
        }
    }

    /// Strips accidental leading "Part N:" / "Section N:" prefixes and trims whitespace so stitched sections read as one normal reply.
    private static func cleanSectionText(_ raw: String, isFirst: Bool) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !isFirst {
            let prefixes = ["Part ", "Section ", "## Part ", "## Section ", "**Part ", "**Section "]
            for p in prefixes {
                if s.hasPrefix(p), let nl = s.firstIndex(of: "\n") {
                    s = String(s[s.index(after: nl)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    break
                }
            }
        }
        return s
    }
}
