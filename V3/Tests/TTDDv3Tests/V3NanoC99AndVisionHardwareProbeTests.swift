import Core
import CoreGraphics
import Foundation
import ImageIO
import MetalBackend
@testable import Mistral5Nano
import Package
import Runtime
import Transport
import XCTest

final class V3NanoC99AndVisionHardwareProbeTests: XCTestCase {
    private func connectAndLoad(
        rawRank: Int,
        tag: String,
        contextLimit: Int = 32_768,
        multiSession: Bool = true
    ) throws -> (
        ring: BidirectionalRingTransport,
        control: Mistral5NanoServeControl,
        backend: NanoDistributedBackend,
        tokenizer: Mistral5NanoTokenizer,
        packageRoot: URL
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
            enableMultiSessionSlots: multiSession
        )
        return (ring, control, backend, tokenizer, packageRoot)
    }

    // MARK: - 1) V3-IDEA-69: 4-rank interleaved ABBA (C99 -O2 router/union/AMX NEON + persistent 4-worker KV pread pool)

    func testV3Idea69FourRankC99KernelsAndPersistentPreadPoolABBA() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_69"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_69=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }

        // Force a `512`-row/rank (`2,048` global token) KV hot ring so a `3,072`-token `>2K` DCP prompt spills
        // `256` cold rows/rank across all 8 sparse blocks, exercising BOTH the per-layer C99 `-O2` router/bitset512/NEON AMX
        // path AND the persistent 4-worker `pread` pool (`preadEncodedColdRowsParallel`) on every decode step!
        setenv("TTDD_NANO_KV_HOT_ROWS", "512", 1)
        setenv("TTDD_NANO_SLOT_KV_HOT", "512", 1)
        setenv("TTDD_NANO_KV_COLD_CACHE_ROWS", "0", 1)
        setenv("TTDD_NANO_MAX_SESSIONS", "2", 1)

        let (ring, _, backend, tokenizer, _) = try connectAndLoad(
            rawRank: rawRank,
            tag: "TTDD-V3-IDEA-69-C99Pool",
            contextLimit: 16_384,
            multiSession: true
        )
        defer { ring.close() }
        let vmBefore = MachVMStatsSnapshot.capture()

        let baseChunk = tokenizer.encode(
            "Compare Swift 6 strict concurrency, value types, and Metal compute pipelines with C++23 templates, SIMD intrinsics, and lock-free ring buffers in thorough detail. "
        )
        var dcpPrompt0 = [1]
        while dcpPrompt0.count < 3_072 { dcpPrompt0.append(contentsOf: baseChunk) }
        dcpPrompt0 = Array(dcpPrompt0.prefix(3_072))
        let shortPrompt1 = [1] + tokenizer.encode("difference rust vs c99 in detail in 10 chapters")
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)

        try backend.acquireSessionSlot(slotID: 0, requestID: 1, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
        try backend.acquireSessionSlot(slotID: 1, requestID: 2, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy)
        var cur = 0
        while cur < dcpPrompt0.count {
            let nxt = min(dcpPrompt0.count, cur + 512)
            try backend.prefillSlotChunk(slotID: 0, tokens: Array(dcpPrompt0[cur..<nxt]), isFirstChunk: cur == 0, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: true)
            cur = nxt
        }
        try backend.prefillSlotChunk(slotID: 1, tokens: shortPrompt1, isFirstChunk: true, captureSnapshotBeforeLastToken: false, promoteToDecodeLRU: false)
        let init0 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 0, stepIndex: 0, cancelSlot: false))
        let init1 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 1, stepIndex: 0, cancelSlot: false))

        // Capture exact `3,072` / `shortPrompt1` slot cursors so every `ABBA` arm rewinds in `O(1)` (`0` re-prefill!)
        // and runs the EXACT same `32` `D = 2` decode steps (`64` tokens/arm)!
        let owned0 = backend.geometry.sparseBlockIndices.map { backend.state.sparseKVStores[$0]!.localCount }
        let rep0 = backend.geometry.sparseBlockIndices.map { backend.state.sparseKVStores[$0]!.allVisibleCount }
        let wide0Count = 3 * 3_072
        let slot0 = try backend.sessionSlot(0)
        let slot1 = try backend.sessionSlot(1)
        let wide0Snap = Array(UnsafeBufferPointer(start: slot0.wideStreamsBuf.contents().bindMemory(to: UInt16.self, capacity: wide0Count), count: wide0Count))
        let wide1Snap = Array(UnsafeBufferPointer(start: slot1.wideStreamsBuf.contents().bindMemory(to: UInt16.self, capacity: wide0Count), count: wide0Count))
        let owned1 = backend.geometry.sparseBlockIndices.map { slot1.sparseKVStores[$0]!.localCount }
        let rep1 = backend.geometry.sparseBlockIndices.map { slot1.sparseKVStores[$0]!.allVisibleCount }
        let gdp0Snap: [Int: (q: [UInt8], k: [UInt8], v: [UInt8], r: [UInt8])] = Dictionary(
            uniqueKeysWithValues: slot0.gdpQConvStates.keys.map { b in
                let qB = slot0.gdpQConvStates[b]!, kB = slot0.gdpKConvStates[b]!, vB = slot0.gdpVConvStates[b]!, rB = slot0.gdpRecurrentStates[b]!
                return (
                    b,
                    (
                        Array(UnsafeRawBufferPointer(start: qB.contents(), count: qB.length)),
                        Array(UnsafeRawBufferPointer(start: kB.contents(), count: kB.length)),
                        Array(UnsafeRawBufferPointer(start: vB.contents(), count: vB.length)),
                        Array(UnsafeRawBufferPointer(start: rB.contents(), count: rB.length))
                    )
                )
            }
        )
        let gdp1Snap: [Int: (q: [UInt8], k: [UInt8], v: [UInt8], r: [UInt8])] = Dictionary(
            uniqueKeysWithValues: slot1.gdpQConvStates.keys.map { b in
                let qB = slot1.gdpQConvStates[b]!, kB = slot1.gdpKConvStates[b]!, vB = slot1.gdpVConvStates[b]!, rB = slot1.gdpRecurrentStates[b]!
                return (
                    b,
                    (
                        Array(UnsafeRawBufferPointer(start: qB.contents(), count: qB.length)),
                        Array(UnsafeRawBufferPointer(start: kB.contents(), count: kB.length)),
                        Array(UnsafeRawBufferPointer(start: vB.contents(), count: vB.length)),
                        Array(UnsafeRawBufferPointer(start: rB.contents(), count: rB.length))
                    )
                )
            }
        )
        let hist0 = slot0.processedTokenHistory
        let hist1 = slot1.processedTokenHistory

        func restoreBothSlotsToPostPrefill() throws {
            for (b, g) in gdp0Snap {
                _ = g.q.withUnsafeBytes { memcpy(slot0.gdpQConvStates[b]!.contents(), $0.baseAddress!, g.q.count) }
                _ = g.k.withUnsafeBytes { memcpy(slot0.gdpKConvStates[b]!.contents(), $0.baseAddress!, g.k.count) }
                _ = g.v.withUnsafeBytes { memcpy(slot0.gdpVConvStates[b]!.contents(), $0.baseAddress!, g.v.count) }
                _ = g.r.withUnsafeBytes { memcpy(slot0.gdpRecurrentStates[b]!.contents(), $0.baseAddress!, g.r.count) }
            }
            for (b, g) in gdp1Snap {
                _ = g.q.withUnsafeBytes { memcpy(slot1.gdpQConvStates[b]!.contents(), $0.baseAddress!, g.q.count) }
                _ = g.k.withUnsafeBytes { memcpy(slot1.gdpKConvStates[b]!.contents(), $0.baseAddress!, g.k.count) }
                _ = g.v.withUnsafeBytes { memcpy(slot1.gdpVConvStates[b]!.contents(), $0.baseAddress!, g.v.count) }
                _ = g.r.withUnsafeBytes { memcpy(slot1.gdpRecurrentStates[b]!.contents(), $0.baseAddress!, g.r.count) }
            }
            for (idx, b) in backend.geometry.sparseBlockIndices.enumerated() {
                try slot0.sparseKVStores[b]!.rewind(ownedRows: owned0[idx], replicatedRows: rep0[idx])
                try slot0.sparseIndexerKeys[b]!.rewind(to: owned0[idx])
                try slot1.sparseKVStores[b]!.rewind(ownedRows: owned1[idx], replicatedRows: rep1[idx])
                try slot1.sparseIndexerKeys[b]!.rewind(to: owned1[idx])
            }
            _ = wide0Snap.withUnsafeBytes { memcpy(slot0.wideStreamsBuf.contents(), $0.baseAddress!, wide0Count * 2) }
            _ = wide1Snap.withUnsafeBytes { memcpy(slot1.wideStreamsBuf.contents(), $0.baseAddress!, wide0Count * 2) }
            memcpy(backend.state.wideStreamsBuf.contents(), slot0.wideStreamsBuf.contents(), wide0Count * 2)
            slot0.processedTokens = hist0.count
            slot0.processedTokenHistory = hist0
            backend.processedTokens = hist0.count
            backend.processedTokenHistory = hist0
            slot1.processedTokens = hist1.count
            slot1.processedTokenHistory = hist1
        }

        func runArm(enableC99AndPool: Bool, steps: Int) throws -> (seqs: [[Int]], msPerStep: Double) {
            let val = enableC99AndPool ? "1" : "0"
            setenv("TTDD_NANO_C99_KERNELS", val, 1)
            try restoreBothSlotsToPostPrefill()
            var toks = [init0, init1]
            var seqs: [[Int]] = [[], []]
            let t0 = DispatchTime.now().uptimeNanoseconds
            for step in 1...steps {
                let outs = try backend.stepMultiSessionDecode(
                    activeSlots: [0, 1], inputTokens: toks, stepIndices: [step, step], cancelMask: 0
                )
                toks[0] = try XCTUnwrap(outs[0])
                toks[1] = try XCTUnwrap(outs[1])
                seqs[0].append(toks[0])
                seqs[1].append(toks[1])
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0 / Double(steps)
            return (seqs, ms)
        }

        // Warmup + verify 100% bit-exact token parity between legacy Swift/concurrentPerform (`0`) and C99+persistent pool (`1`):
        let warmLegacy = try runArm(enableC99AndPool: false, steps: 24)
        let warmC99 = try runArm(enableC99AndPool: true, steps: 24)
        XCTAssertEqual(warmC99.seqs, warmLegacy.seqs, "C99 -O2 router/AMX NEON + persistent pread pool must match Swift reference bit-for-bit")

        // 4 rounds of `ABBA, BAAB, ABBA, BAAB` (`8` paired arms each, `24` `D = 2` DCP+cold-KV steps/arm):
        var legacyMs: [Double] = []
        var c99Ms: [Double] = []
        for round in 0..<4 {
            let order = (round % 2 == 0) ? [false, true, true, false] : [true, false, false, true]
            for flag in order {
                let res = try runArm(enableC99AndPool: flag, steps: 24)
                XCTAssertEqual(res.seqs, warmLegacy.seqs)
                if flag { c99Ms.append(res.msPerStep) } else { legacyMs.append(res.msPerStep) }
            }
        }

        try backend.releaseSessionSlot(slotID: 0)
        try backend.releaseSessionSlot(slotID: 1)
        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        XCTAssertEqual(vmDelta.swapouts, 0)

        let mLeg = legacyMs.reduce(0, +) / Double(legacyMs.count)
        let mC99 = c99Ms.reduce(0, +) / Double(c99Ms.count)
        var wins = 0
        for i in 0..<legacyMs.count where c99Ms[i] < legacyMs[i] { wins += 1 }
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_69_ABBA rank=%d swapouts=%llu legacy_ms=[%@](mean=%.3f) c99_pool_ms=[%@](mean=%.3f,delta=%.3f,wins=%d/%d)\n",
                rawRank, vmDelta.swapouts,
                legacyMs.map { String(format: "%.3f", $0) }.joined(separator: ","), mLeg,
                c99Ms.map { String(format: "%.3f", $0) }.joined(separator: ","), mC99,
                mC99 - mLeg, wins, legacyMs.count
            ).utf8))
    }

    // MARK: - 2) V3-IDEA-71: 4-rank Pixtral `.visionEmbedding` cache + synthetic image-span multimodal prefix restore TTFT ABBA & parity

    func testV3Idea71FourRankPixtralVisionEmbeddingCacheAndMultimodalPrefixRestoreABBA() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_71"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_71=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }

        let (ring, control, backend, tokenizer, packageRoot) = try connectAndLoad(
            rawRank: rawRank,
            tag: "TTDD-V3-IDEA-71-VisionCache",
            contextLimit: 16_384,
            multiSession: false
        )
        defer { ring.close() }
        let vmBefore = MachVMStatsSnapshot.capture()

        // Generate a deterministic `224 x 224` PNG image on Rank 0 (`max |diff| == 0.0 <= 1.5e-6` BF16 parity + 30-layer tower benchmark):
        var pngData = Data()
        if rawRank == 0 {
            let width = 224
            let height = 224
            var rgba = [UInt8](repeating: 255, count: width * height * 4)
            for y in 0..<height {
                for x in 0..<width {
                    let off = (y * width + x) * 4
                    rgba[off] = UInt8((x * 17 + y * 3) & 0xFF)
                    rgba[off + 1] = UInt8((y * 19 + 40) & 0xFF)
                    rgba[off + 2] = UInt8(((x ^ y) * 11) & 0xFF)
                    rgba[off + 3] = 255
                }
            }
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            let ctx = try XCTUnwrap(
                CGContext(
                    data: &rgba,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width * 4,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                )
            )
            let cgImg = try XCTUnwrap(ctx.makeImage())
            let mData = NSMutableData()
            let dest = try XCTUnwrap(CGImageDestinationCreateWithData(mData, "public.png" as CFString, 1, nil))
            CGImageDestinationAddImage(dest, cgImg, nil)
            XCTAssertTrue(CGImageDestinationFinalize(dest))
            pngData = mData as Data
        }

        // Build a realistic 920-token system preamble (`> 896` pinned system milestone!) + image + multi-turn user follow-up:
        let sysChunk = tokenizer.encode(
            "You are TinyTitan Datacenter Lead Engineer analyzing multimodal hardware telemetry diagrams and memory layout charts with strict deterministic precision. "
        )
        var sysPreamble = [1]
        while sysPreamble.count < 920 { sysPreamble.append(contentsOf: sysChunk) }
        sysPreamble = Array(sysPreamble.prefix(920))
        let turn1Question = tokenizer.encode("Describe the primary color gradient in this diagram in one concise sentence.")
        let turn2FollowUp = tokenizer.encode(" Now give two technical observations about its horizontal versus vertical frequency.")
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)

        // Verify `max |diff| <= 1.5e-6` (`0.0` exact BF16 parity) between uncached vision tower and `.visionEmbedding` RAM + SQLite hits on Rank 0:
        var coldVisionOut: Mistral5NanoVisionOutput?
        if rawRank == 0 {
            Mistral5NanoVisionEmbeddingCache.shared.clearRAM()
            setenv("TTDD_VISION_EMBEDDING_CACHE", "0", 1)
            let refOut = try Mistral5NanoVisionEncoder.encode(image: pngData, packagesRoot: packageRoot)
            setenv("TTDD_VISION_EMBEDDING_CACHE", "1", 1)
            let missOut = try Mistral5NanoVisionEncoder.encode(image: pngData, packagesRoot: packageRoot)
            let ramHitOut = try Mistral5NanoVisionEncoder.encode(image: pngData, packagesRoot: packageRoot)
            XCTAssertEqual(refOut.rows.count, ramHitOut.rows.count)
            var maxAbsDiff: Float = 0
            for idx in 0..<refOut.rows.count {
                let d = abs(refOut.rows[idx] - ramHitOut.rows[idx])
                if d > maxAbsDiff { maxAbsDiff = d }
            }
            XCTAssertLessThanOrEqual(maxAbsDiff, 1.5e-6, "Cached BF16 vision embedding max |diff| \(maxAbsDiff) must be <= 1.5e-6")
            XCTAssertEqual(missOut.rows, ramHitOut.rows)
            XCTAssertLessThanOrEqual(Mistral5NanoVisionEmbeddingCache.shared.usedRAMBytes, 64 * 1024 * 1024)
            coldVisionOut = ramHitOut
        }

        // Prime Turn 1 once so the pinned `896`-token system snapshot AND the Turn-1 multimodal prefix snapshot are populated:
        func runMultimodalTurn(isFollowUp: Bool, enableVisionAndPrefixCache: Bool) throws -> (ttftMs: Double, visionMs: Double, restored: Int, seq: [Int]) {
            var visionMs = 0.0
            var mediaRows: [Float]?
            var expansion: [Int] = []
            if rawRank == 0 {
                setenv("TTDD_VISION_EMBEDDING_CACHE", enableVisionAndPrefixCache ? "1" : "0", 1)
                let tv0 = DispatchTime.now().uptimeNanoseconds
                let out = try Mistral5NanoVisionEncoder.encode(image: pngData, packagesRoot: packageRoot)
                visionMs = Double(DispatchTime.now().uptimeNanoseconds - tv0) / 1_000_000.0
                let digest = enableVisionAndPrefixCache
                    ? Mistral5NanoVisionEncoder.imageCacheDigest(data: pngData, packagesRoot: packageRoot)
                    : nil
                expansion = Mistral5NanoVisionEncoder.placeholderTokens(
                    gridWidth: out.gridWidth,
                    gridHeight: out.gridHeight,
                    mediaDigestHex: digest
                )
                mediaRows = out.rows
                _ = coldVisionOut
            }
            let suffix = isFollowUp ? (turn1Question + turn2FollowUp) : turn1Question
            let localPrompt = (rawRank == 0) ? (sysPreamble + expansion + suffix) : [0]
            let req = Mistral5NanoServeRequest(
                requestID: 1,
                prompts: [localPrompt],
                maxTokens: [8],
                samplings: [greedy],
                eosID: 2,
                allowPrefixCache: enableVisionAndPrefixCache,
                constraintActive: false,
                prefixMilestones: []
            )
            let synced = try XCTUnwrap(try control.broadcast(request: rawRank == 0 ? req : nil))
            let prompt = synced.prompts[0]
            let t0 = DispatchTime.now().uptimeNanoseconds
            var agreed: Int? = nil
            if synced.allowPrefixCache {
                let prop = backend.proposeLongestPrefixRestoreLength(promptTokens: prompt)
                let allProps = try control.allGatherUInt32(UInt32(clamping: prop))
                let cand = (allProps.first ?? 0) > 0 && allProps.allSatisfy({ $0 == allProps.first }) ? Int(allProps[0]) : 0
                let avail = cand > 0 ? backend.canRestoreLongestPrefixExact(promptTokens: prompt, tokenCount: cand) : false
                let allAvail = try control.allTrue(avail)
                agreed = (cand > 0 && allAvail) ? cand : 0
            }
            let restored = try backend.prefill(
                tokens: prompt,
                allowPrefixCache: synced.allowPrefixCache,
                mediaRows: mediaRows,
                agreedRestoreTokenCount: agreed
            )
            var tok = try backend.sampleNextToken(sampling: greedy)
            let ttftTotalMs = visionMs + (Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0)
            var seq = [tok]
            for _ in 1..<8 {
                try backend.advanceSingleToken(token: tok)
                tok = try backend.sampleNextToken(sampling: greedy)
                seq.append(tok)
            }
            return (ttftTotalMs, visionMs, restored, seq)
        }

        // Reference uncached Turn-2 output (`allowPrefixCache = false`, full 30-layer vision tower + full prefill):
        let refUncachedTurn2 = try runMultimodalTurn(isFollowUp: true, enableVisionAndPrefixCache: false)

        // Prime Turn 1 with caching enabled, then run interleaved `ABBA` on Turn-2 multi-turn follow-up!
        _ = try runMultimodalTurn(isFollowUp: false, enableVisionAndPrefixCache: true)

        var baseTTFT: [Double] = []
        var cachedTTFT: [Double] = []
        var baseVision: [Double] = []
        var cachedVision: [Double] = []
        var lastRestored = 0

        for useCache in [false, true, true, false] {
            if useCache {
                // Ensure Turn 1's snapshot is warm in RAM before measuring Turn 2 follow-up (since Arm A's uncached reset clears unpinned RAM state if needed):
                _ = try runMultimodalTurn(isFollowUp: false, enableVisionAndPrefixCache: true)
            }
            let r = try runMultimodalTurn(isFollowUp: true, enableVisionAndPrefixCache: useCache)
            XCTAssertEqual(r.seq, refUncachedTurn2.seq, "Cached vision embedding + multimodal prefix restore must match uncached greedy output 100%")
            if useCache {
                XCTAssertGreaterThan(r.restored, 900, "Multimodal follow-up must restore pre-media + turn-1 prefix (>900 tokens)")
                cachedTTFT.append(r.ttftMs)
                cachedVision.append(r.visionMs)
                lastRestored = r.restored
            } else {
                baseTTFT.append(r.ttftMs)
                baseVision.append(r.visionMs)
            }
        }

        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        XCTAssertEqual(vmDelta.swapouts, 0)
        let ramUsedMiB = Double(Mistral5NanoVisionEmbeddingCache.shared.usedRAMBytes) / 1_048_576.0
        XCTAssertLessThanOrEqual(ramUsedMiB, 64.0)

        let mBase = baseTTFT.reduce(0, +) / Double(baseTTFT.count)
        let mCached = cachedTTFT.reduce(0, +) / Double(cachedTTFT.count)
        let mVisBase = baseVision.reduce(0, +) / Double(baseVision.count)
        let mVisCached = cachedVision.reduce(0, +) / Double(cachedVision.count)
        let cutPct = ((mBase - mCached) / mBase) * 100.0
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_71_ABBA rank=%d swapouts=%llu ram_mib=%.2f restored=%d base_ttft_ms=[%.1f,%.1f](mean=%.1f,vis=%.1f) cached_ttft_ms=[%.1f,%.1f](mean=%.1f,vis=%.3f,cut=-%.2f%%) seq8=[%@]\n",
                rawRank, vmDelta.swapouts, ramUsedMiB, lastRestored,
                baseTTFT[0], baseTTFT[1], mBase, mVisBase,
                cachedTTFT[0], cachedTTFT[1], mCached, mVisCached, cutPct,
                refUncachedTurn2.seq.map(String.init).joined(separator: ",")
            ).utf8))
    }
}
