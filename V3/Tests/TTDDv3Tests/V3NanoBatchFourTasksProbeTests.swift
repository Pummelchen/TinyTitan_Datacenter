import Core
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Runtime
import Transport
import XCTest

final class V3NanoBatchFourTasksProbeTests: XCTestCase {
    private func connectAndLoad(
        rawRank: Int,
        tag: String,
        contextLimit: Int = 16_384,
        multiSession: Bool = true,
        l1Override: Int? = nil
    ) throws -> (
        ring: BidirectionalRingTransport,
        control: Mistral5NanoServeControl,
        backend: NanoDistributedBackend,
        tokenizer: Mistral5NanoTokenizer
    ) {
        if ProcessInfo.processInfo.environment["TTDD_RING_FP16_ANY"] == nil {
            setenv("TTDD_RING_FP16_ANY", "1", 1)
        }
        guard let rank = Rank(rawValue: UInt8(rawRank)) else {
            throw Mistral5NanoMetalError.invalidBuffer("bad rank \(rawRank)")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let packageRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: packageRoot,
            rank: rawRank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let digest = Digest.sha256(Data(tag.utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: 4 * 1024 * 1024,
            timeoutSeconds: 600,
            forceFP32Wire: false
        )
        let collectives = Mistral5NanoRingCollectives(transport: ring)
        let control = Mistral5NanoServeControl(transport: ring, rank: rawRank, worldSize: 4)
        let context = try MetalContext()
        let backend = try NanoDistributedBackend(
            reader: reader,
            collectives: collectives,
            context: context,
            contextLimit: contextLimit,
            l1Slots: l1Override,
            enableMultiSessionSlots: multiSession
        )
        return (ring, control, backend, tokenizer)
    }

    // MARK: - 1) V3-IDEA-76: Dedicated M=2 (`batch2_fast` / `batch2_f32x_fast`) 4-rank parity vs solo + 6-pair ABBA

    func testV3Idea76FourRankBatch2GEMMSoloParityAndABBA() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_76"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_76=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        // Keep S3-FIFO off during the isolated V3-IDEA-76 GEMM A/B so only `TTDD_NANO_BATCH2_GEMM` varies:
        setenv("TTDD_S3FIFO_CACHE", "0", 1)
        let (ring, _, backend, tokenizer) = try connectAndLoad(
            rawRank: rawRank, tag: "TTDD-V3-IDEA-76-Probe", contextLimit: 16_384, multiSession: true
        )
        defer { ring.close() }

        let prompts = [
            [1] + tokenizer.encode("difference swift vs c++ in detail in 10 chapters"),
            [1] + tokenizer.encode("difference rust vs go in detail in 10 chapters"),
        ]
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)
        let vmBefore = MachVMStatsSnapshot.capture()

        // Solo reference sequences (`D = 1` on slot 0) for prompt 0 and prompt 1 (`16` tokens each):
        var soloRefs: [[Int]] = [[], []]
        for pIdx in 0..<2 {
            try backend.acquireSessionSlot(
                slotID: 0, requestID: 10 + pIdx, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
            try backend.prefillSlotChunk(
                slotID: 0, tokens: prompts[pIdx], isFirstChunk: true, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: false)
            var tok = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 0, stepIndex: 0, cancelSlot: false))
            for step in 1...16 {
                let outs = try backend.stepMultiSessionDecode(activeSlots: [0], inputTokens: [tok], stepIndices: [step], cancelMask: 0)
                tok = try XCTUnwrap(outs[0])
                soloRefs[pIdx].append(tok)
            }
            try backend.releaseSessionSlot(slotID: 0)
        }

        func runD2Arm(useBatch2: Bool, steps: Int) throws -> (seqs: [[Int]], msPerStep: Double) {
            setenv("TTDD_NANO_BATCH2_GEMM", useBatch2 ? "1" : "0", 1)
            var inToks = [0, 0]
            for s in 0..<2 {
                try backend.acquireSessionSlot(
                    slotID: s, requestID: 100 + s, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
                try backend.prefillSlotChunk(
                    slotID: s, tokens: prompts[s], isFirstChunk: true, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: false)
                inToks[s] = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: s, stepIndex: 0, cancelSlot: false))
            }
            var seqs: [[Int]] = [[], []]
            var stepIdxs = [1, 1]
            let t0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0..<steps {
                let outs = try backend.stepMultiSessionDecode(
                    activeSlots: [0, 1], inputTokens: inToks, stepIndices: stepIdxs, cancelMask: 0)
                let tA = try XCTUnwrap(outs[0])
                let tB = try XCTUnwrap(outs[1])
                seqs[0].append(tA)
                seqs[1].append(tB)
                inToks[0] = tA
                inToks[1] = tB
                stepIdxs[0] += 1
                stepIdxs[1] += 1
            }
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            for s in 0..<2 { try backend.releaseSessionSlot(slotID: s) }
            return (seqs, elapsedMs / Double(steps))
        }

        // Warmup (`32` full D=2 steps on each arm) + verify bit-for-bit parity vs solo decode (`16` tokens) AND `batch4(V=2)` (`32` tokens):
        let warm4 = try runD2Arm(useBatch2: false, steps: 32)
        let warm2 = try runD2Arm(useBatch2: true, steps: 32)
        XCTAssertEqual(warm2.seqs, warm4.seqs, "D=2 batch2 GEMM must match batch4(V=2) bit-for-bit over 32 steps")
        XCTAssertEqual(Array(warm2.seqs[0].prefix(16)), soloRefs[0], "D=2 batch2 lane 0 must match solo decode")
        XCTAssertEqual(Array(warm2.seqs[1].prefix(16)), soloRefs[1], "D=2 batch2 lane 1 must match solo decode")

        // 4 rounds of `ABBA, BAAB, ABBA, BAAB` (`8` paired arms each, `32` steps = `64` tokens/arm):
        var arm4Ms: [Double] = []
        var arm2Ms: [Double] = []
        for pair in 0..<4 {
            let order = (pair % 2 == 0) ? [false, true, true, false] : [true, false, false, true]
            for useB2 in order {
                let r = try runD2Arm(useBatch2: useB2, steps: 32)
                XCTAssertEqual(r.seqs, warm4.seqs)
                if useB2 { arm2Ms.append(r.msPerStep) } else { arm4Ms.append(r.msPerStep) }
            }
        }
        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        XCTAssertEqual(vmDelta.swapouts, 0)

        let m4 = arm4Ms.reduce(0, +) / Double(arm4Ms.count)
        let m2 = arm2Ms.reduce(0, +) / Double(arm2Ms.count)
        var wins = 0
        for i in 0..<arm4Ms.count where arm2Ms[i] < arm4Ms[i] { wins += 1 }
        let s4 = arm4Ms.map { String(format: "%.3f", $0) }.joined(separator: ",")
        let s2 = arm2Ms.map { String(format: "%.3f", $0) }.joined(separator: ",")
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_76_ABBA rank=%d swapouts=%llu batch4_ms=[%@](mean=%.3f) batch2_ms=[%@](mean=%.3f,delta=%.3f,wins=%d/%d)\n",
                rawRank, vmDelta.swapouts, s4, m4, s2, m2, m2 - m4, wins, arm4Ms.count
            ).utf8))
    }

    // MARK: - 2) V3-IDEA-65: Session-aware 2-session L1 sizing (`2,048` -> `2,256`) >2K DCP 4-rank ABBA & IOGPU gate

    func testV3Idea65FourRankTwoSessionL1SizingDCPAndMemoryGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_65"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_65=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let l1Target = Int(ProcessInfo.processInfo.environment["TTDD_PROBE_65_L1"] ?? "2256") ?? 2256
        setenv("TTDD_S3FIFO_CACHE", "0", 1)
        let (ring, _, backend, tokenizer) = try connectAndLoad(
            rawRank: rawRank, tag: "TTDD-V3-IDEA-65-\(l1Target)", contextLimit: 32_768, multiSession: true, l1Override: l1Target
        )
        defer { ring.close() }

        let vmBefore = MachVMStatsSnapshot.capture()
        let iogpuMiB = Double(backend.context.device.currentAllocatedSize) / 1_048_576.0
        XCTAssertLessThan(iogpuMiB, 4_300.0, "IOGPU \(iogpuMiB) MiB must stay strictly < 4,300 MiB on rank \(rawRank)")
        XCTAssertEqual(backend.experts.l1Capacity, l1Target)

        // Build a `2,240`-token `>2K` DCP prompt (`> dsaWindowTokens = 2,048`) to exercise real `>2K` DCP decode + routed MoE working set:
        let baseChunk = tokenizer.encode(
            "Compare Swift and C++ memory models, ARC versus RAII, value semantics, generics versus templates, SIMD vectorization, and concurrency in thorough technical detail. "
        )
        var longPrompt = [1]
        while longPrompt.count < 2_240 {
            longPrompt.append(contentsOf: baseChunk)
        }
        longPrompt = Array(longPrompt.prefix(2_240))
        let p2 = [1] + tokenizer.encode("difference rust vs c99 in detail in 10 chapters")
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)

        // Prefill `2,240`-token prompt into Slot 0 (super-prefill) and `p2` into Slot 1:
        try backend.acquireSessionSlot(slotID: 0, requestID: 1, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
        try backend.acquireSessionSlot(slotID: 1, requestID: 2, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
        var cursor = 0
        while cursor < longPrompt.count {
            let end = min(longPrompt.count, cursor + 256)
            try backend.prefillSlotChunk(
                slotID: 0, tokens: Array(longPrompt[cursor..<end]), isFirstChunk: cursor == 0, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: true)
            cursor = end
        }
        try backend.prefillSlotChunk(slotID: 1, tokens: p2, isFirstChunk: true, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: false)
        var tok0 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 0, stepIndex: 0, cancelSlot: false))
        var tok1 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 1, stepIndex: 0, cancelSlot: false))

        // Warmup 12 steps, then measure 48 steps of `>2K` DCP `D = 1` and 32 steps of `>2K` DCP `D = 2`:
        for step in 1...12 {
            let outs = try backend.stepMultiSessionDecode(activeSlots: [0], inputTokens: [tok0], stepIndices: [step], cancelMask: 0)
            tok0 = try XCTUnwrap(outs[0])
        }
        backend.experts.resetTelemetry()
        let tD1Start = DispatchTime.now().uptimeNanoseconds
        var seq0: [Int] = []
        for step in 13...60 {
            let outs = try backend.stepMultiSessionDecode(activeSlots: [0], inputTokens: [tok0], stepIndices: [step], cancelMask: 0)
            tok0 = try XCTUnwrap(outs[0])
            seq0.append(tok0)
        }
        let d1Ms = Double(DispatchTime.now().uptimeNanoseconds - tD1Start) / 1_000_000.0 / 48.0
        let d1Hits = backend.experts.l1HitCount
        let d1NVMe = backend.experts.nvmeDemandCount
        let d1Total = max(1, d1Hits + backend.experts.l2HitCount + backend.experts.prefetchHitCount + d1NVMe)
        let d1HitPct = (Double(d1Hits) / Double(d1Total)) * 100.0

        backend.experts.resetTelemetry()
        let tD2Start = DispatchTime.now().uptimeNanoseconds
        var step0 = 61
        var step1 = 1
        for _ in 0..<32 {
            let outs = try backend.stepMultiSessionDecode(
                activeSlots: [0, 1], inputTokens: [tok0, tok1], stepIndices: [step0, step1], cancelMask: 0)
            tok0 = try XCTUnwrap(outs[0])
            tok1 = try XCTUnwrap(outs[1])
            step0 += 1
            step1 += 1
        }
        let d2Ms = Double(DispatchTime.now().uptimeNanoseconds - tD2Start) / 1_000_000.0 / 32.0
        let d2Hits = backend.experts.l1HitCount
        let d2NVMe = backend.experts.nvmeDemandCount
        let d2Total = max(1, d2Hits + backend.experts.l2HitCount + backend.experts.prefetchHitCount + d2NVMe)
        let d2HitPct = (Double(d2Hits) / Double(d2Total)) * 100.0

        try backend.releaseSessionSlot(slotID: 0)
        try backend.releaseSessionSlot(slotID: 1)
        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        let peakIOGPU = Double(backend.context.device.currentAllocatedSize) / 1_048_576.0
        XCTAssertEqual(vmDelta.swapouts, 0)
        XCTAssertLessThan(peakIOGPU, 4_300.0)

        let prefix8 = seq0.prefix(8).map(String.init).joined(separator: ",")
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_65_RES rank=%d l1=%d iogpu_mib=%.1f swapouts=%llu d1_dcp_ms=%.3f(%.2ftok/s,hit=%.2f%%,nvme=%llu) d2_dcp_ms=%.3f(%.2ftok/s_agg,hit=%.2f%%,nvme=%llu) seq8=[%@]\n",
                rawRank, l1Target, peakIOGPU, vmDelta.swapouts,
                d1Ms, 1000.0 / d1Ms, d1HitPct, d1NVMe,
                d2Ms, 2000.0 / d2Ms, d2HitPct, d2NVMe,
                prefix8
            ).utf8))
    }

    // MARK: - 3) V3-IDEA-68: S3-FIFO vs Legacy Clock-LFU (`TTDD_S3FIFO_CACHE=1` vs `0`) 4-rank D=1 & D=2 ABBA

    func testV3Idea68FourRankS3FIFOEvictionD1AndD2Result() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_68"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_68=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let s3Flag = ProcessInfo.processInfo.environment["TTDD_S3FIFO_CACHE"] ?? "0"
        let (ring, _, backend, tokenizer) = try connectAndLoad(
            rawRank: rawRank, tag: "TTDD-V3-IDEA-68-\(s3Flag)", contextLimit: 16_384, multiSession: true
        )
        defer { ring.close() }

        let vmBefore = MachVMStatsSnapshot.capture()
        let p0 = [1] + tokenizer.encode("difference swift vs c++ in detail in 10 chapters")
        let p1 = [1] + tokenizer.encode("difference python vs rust in detail in 10 chapters")
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)

        // 1) D = 1 sustained 64-token decode after shielded prompt prefill (`promoteToDecodeLRU: true`):
        try backend.acquireSessionSlot(slotID: 0, requestID: 1, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
        try backend.prefillSlotChunk(slotID: 0, tokens: p0, isFirstChunk: true, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: true)
        var t0 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 0, stepIndex: 0, cancelSlot: false))
        backend.experts.resetTelemetry()
        let d1Start = DispatchTime.now().uptimeNanoseconds
        var seqD1: [Int] = []
        for step in 1...64 {
            let outs = try backend.stepMultiSessionDecode(activeSlots: [0], inputTokens: [t0], stepIndices: [step], cancelMask: 0)
            t0 = try XCTUnwrap(outs[0])
            seqD1.append(t0)
        }
        let d1Ms = Double(DispatchTime.now().uptimeNanoseconds - d1Start) / 1_000_000.0 / 64.0
        let d1Hit = backend.experts.l1HitCount
        let d1Tot = max(1, d1Hit + backend.experts.l2HitCount + backend.experts.prefetchHitCount + backend.experts.nvmeDemandCount)
        let d1HitPct = (Double(d1Hit) / Double(d1Tot)) * 100.0
        let d1NVMe = backend.experts.nvmeDemandCount

        // 2) D = 2 sustained 64-step (128-token) two-session decode (Slot 1 joins with distinct topic):
        try backend.acquireSessionSlot(slotID: 1, requestID: 2, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
        try backend.prefillSlotChunk(slotID: 1, tokens: p1, isFirstChunk: true, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: false)
        var t1 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 1, stepIndex: 0, cancelSlot: false))
        backend.experts.resetTelemetry()
        let d2Start = DispatchTime.now().uptimeNanoseconds
        var s0Step = 65
        var s1Step = 1
        for _ in 0..<64 {
            let outs = try backend.stepMultiSessionDecode(
                activeSlots: [0, 1], inputTokens: [t0, t1], stepIndices: [s0Step, s1Step], cancelMask: 0)
            t0 = try XCTUnwrap(outs[0])
            t1 = try XCTUnwrap(outs[1])
            s0Step += 1
            s1Step += 1
        }
        let d2Ms = Double(DispatchTime.now().uptimeNanoseconds - d2Start) / 1_000_000.0 / 64.0
        let d2Hit = backend.experts.l1HitCount
        let d2Tot = max(1, d2Hit + backend.experts.l2HitCount + backend.experts.prefetchHitCount + backend.experts.nvmeDemandCount)
        let d2HitPct = (Double(d2Hit) / Double(d2Tot)) * 100.0
        let d2NVMe = backend.experts.nvmeDemandCount

        try backend.releaseSessionSlot(slotID: 0)
        try backend.releaseSessionSlot(slotID: 1)
        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        XCTAssertEqual(vmDelta.swapouts, 0)
        let prefix8 = seqD1.prefix(8).map(String.init).joined(separator: ",")
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_68_RES rank=%d s3=%@ swapouts=%llu d1_ms=%.3f(%.2ftok/s,hit=%.2f%%,nvme=%llu) d2_ms=%.3f(%.2ftok/s_agg,hit=%.2f%%,nvme=%llu) seq8=[%@]\n",
                rawRank, s3Flag, vmDelta.swapouts,
                d1Ms, 1000.0 / d1Ms, d1HitPct, d1NVMe,
                d2Ms, 2000.0 / d2Ms, d2HitPct, d2NVMe,
                prefix8
            ).utf8))
    }

    // MARK: - 4) V3-IDEA-67: Adaptive MTP K gating (`TTDD_NANO_MTP_ADAPTIVE=1` vs `0`) Cold & Warm Canonical + Greedy/MinP Parity

    func testV3Idea67FourRankAdaptiveMTPGateColdWarmAndParity() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_67"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_67=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        setenv("TTDD_NANO_MTP", "1", 1)
        setenv("TTDD_S3FIFO_CACHE", "0", 1)
        let adaptiveFlag = ProcessInfo.processInfo.environment["TTDD_NANO_MTP_ADAPTIVE"] ?? "1"
        let (ring, _, backend, tokenizer) = try connectAndLoad(
            rawRank: rawRank, tag: "TTDD-V3-IDEA-67-\(adaptiveFlag)", contextLimit: 16_384, multiSession: false
        )
        defer { ring.close() }
        XCTAssertNotNil(backend.mtpDraftEngine, "MTP draft engine must load when TTDD_NANO_MTP=1")
        // Verify V3-IDEA-67 + V3-IDEA-65 main L1 >= 2,144 invariant alongside isolated mtpCache!
        XCTAssertGreaterThanOrEqual(backend.experts.l1Capacity, 2_144)

        let vmBefore = MachVMStatsSnapshot.capture()
        let prompt = [1] + tokenizer.encode("difference swift vs c++ in detail in 10 chapters")
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)
        let minP = Mistral5NanoServeSampling(temperature: 0.7, topK: nil, topP: 1.0, minP: 0.05, seed: 777)

        func runSpecGeneration(
            maxTokens: Int,
            sampling: Mistral5NanoServeSampling,
            allowPrefixCache: Bool
        ) throws -> (
            tokens: [Int], elapsedMs: Double, nvme: UInt64, l1HitPct: Double, prop: UInt64, acc: UInt64
        ) {
            backend.resetSequence(clearPrefixCache: !allowPrefixCache)
            _ = try backend.prefill(tokens: prompt, allowPrefixCache: allowPrefixCache)
            backend.experts.resetTelemetry()
            let propBefore = backend.mtpProposedDraftCount
            let accBefore = backend.mtpAcceptedDraftCount
            let t0 = DispatchTime.now().uptimeNanoseconds
            var generated: [Int] = []
            let s0 = Mistral5NanoServeSampling(
                temperature: sampling.temperature, topK: sampling.topK, topP: sampling.topP, minP: sampling.minP, seed: sampling.seed)
            var bonus = try backend.sampleNextToken(sampling: s0)
            generated.append(bonus)
            while generated.count < maxTokens {
                let rem = maxTokens - generated.count
                if rem == 1 {
                    try backend.advanceSingleToken(token: bonus)
                    let sf = Mistral5NanoServeSampling(
                        temperature: sampling.temperature, topK: sampling.topK, topP: sampling.topP, minP: sampling.minP,
                        seed: sampling.seed &+ UInt64(generated.count))
                    let last = try backend.sampleNextToken(sampling: sf)
                    generated.append(last)
                    break
                }
                let res = try backend.stepSpeculativeMTP(
                    currentBonusToken: bonus,
                    maxDrafts: min(2, rem - 1),
                    baseSampling: sampling,
                    stepSeedBase: sampling.seed &+ UInt64(generated.count),
                    eosID: 2
                )
                for tok in res.acceptedDrafts {
                    generated.append(tok)
                    if generated.count >= maxTokens { break }
                }
                if generated.count < maxTokens {
                    generated.append(res.nextBonusToken)
                }
                bonus = res.nextBonusToken
            }
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            let h = backend.experts.l1HitCount &+ backend.experts.l2HitCount &+ backend.experts.prefetchHitCount
            let tot = max(1, h + backend.experts.nvmeDemandCount)
            let hitPct = (Double(h) / Double(tot)) * 100.0
            return (
                generated,
                elapsedMs,
                backend.experts.nvmeDemandCount,
                hitPct,
                backend.mtpProposedDraftCount - propBefore,
                backend.mtpAcceptedDraftCount - accBefore
            )
        }

        // 1. Cold Request 1 (`36` greedy tokens on fresh cold L1 cache right after boot, populating prefix cache):
        backend.resetAdaptiveMTPGate()
        let coldRun = try runSpecGeneration(maxTokens: 36, sampling: greedy, allowPrefixCache: true)

        // 2. Warm Request 2 & Warm Request 3 (`36` greedy tokens — working set `~3,100 > 2,144` L1 slots):
        _ = try runSpecGeneration(maxTokens: 36, sampling: greedy, allowPrefixCache: true)
        let warmRun = try runSpecGeneration(maxTokens: 36, sampling: greedy, allowPrefixCache: true)
        XCTAssertEqual(warmRun.tokens, coldRun.tokens, "Cold and warm greedy MTP runs must produce 100% identical 36-token sequence")

        // 2b. L1-fitting Warm Burst (`16` greedy tokens — working set `~1,450 < 2,144` L1 slots -> `hitRate16 >= 93%` -> `K = 2` active!):
        _ = try runSpecGeneration(maxTokens: 16, sampling: greedy, allowPrefixCache: true)
        let warmBurst16 = try runSpecGeneration(maxTokens: 16, sampling: greedy, allowPrefixCache: true)
        XCTAssertEqual(warmBurst16.tokens, Array(coldRun.tokens.prefix(16)), "Warm 16-token L1-hit burst must match cold greedy prefix 100%")

        // 3. Exact `K = 0` single-token oracle greedy parity check (`36` tokens) + 4-rank deterministic `min_p` lockstep check (`24` tokens):
        backend.resetSequence(clearPrefixCache: false)
        _ = try backend.prefill(tokens: prompt, allowPrefixCache: true)
        var k0Greedy: [Int] = []
        for step in 0..<36 {
            let tok = try backend.sampleNextToken(
                sampling: Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42 &+ UInt64(step)))
            k0Greedy.append(tok)
            if step + 1 < 36 { try backend.advanceSingleToken(token: tok) }
        }
        XCTAssertEqual(coldRun.tokens, k0Greedy, "Adaptive MTP greedy output must match K=0 oracle 100% across all 36 tokens")

        let specMinP1 = try runSpecGeneration(maxTokens: 24, sampling: minP, allowPrefixCache: true)
        let specMinP2 = try runSpecGeneration(maxTokens: 24, sampling: minP, allowPrefixCache: true)
        XCTAssertEqual(specMinP1.tokens, specMinP2.tokens, "Stochastic min_p MTP output must be 100% deterministic across repeated runs and all 4 ranks")

        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        let iogpuMiB = Double(backend.context.device.currentAllocatedSize) / 1_048_576.0
        XCTAssertEqual(vmDelta.swapouts, 0)
        XCTAssertLessThan(iogpuMiB, 4_300.0)

        let coldTokS = 36.0 / (coldRun.elapsedMs / 1000.0)
        let warmTokS = 36.0 / (warmRun.elapsedMs / 1000.0)
        let burst16TokS = 16.0 / (warmBurst16.elapsedMs / 1000.0)
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_67_RES rank=%d adaptive=%@ l1=%d iogpu_mib=%.1f swapouts=%llu cold_tok_s=%.2f(%.1fms,hit=%.2f%%,nvme=%llu,acc=%llu/%llu) warm36_tok_s=%.2f(%.1fms,hit=%.2f%%,nvme=%llu,acc=%llu/%llu) burst16_tok_s=%.2f(%.1fms,hit=%.2f%%,nvme=%llu,acc=%llu/%llu)\n",
                rawRank, adaptiveFlag, backend.experts.l1Capacity, iogpuMiB, vmDelta.swapouts,
                coldTokS, coldRun.elapsedMs, coldRun.l1HitPct, coldRun.nvme, coldRun.acc, coldRun.prop,
                warmTokS, warmRun.elapsedMs, warmRun.l1HitPct, warmRun.nvme, warmRun.acc, warmRun.prop,
                burst16TokS, warmBurst16.elapsedMs, warmBurst16.l1HitPct, warmBurst16.nvme, warmBurst16.acc, warmBurst16.prop
            ).utf8))
    }
}
