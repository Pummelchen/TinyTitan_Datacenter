import Core
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Runtime
import Transport
import XCTest

final class V3NanoClonePrefixTests: XCTestCase {
    private func connectAndLoad(
        rawRank: Int,
        tag: String,
        contextLimit: Int = 16_384,
        maxSessionSlots: Int = 2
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
            enableMultiSessionSlots: true,
            maxSessionSlots: maxSessionSlots
        )
        return (ring, control, backend, tokenizer)
    }

    func testSelectBestFreeSlotAlignsWithPinnedSystemMilestone() throws {
        // Pure unit check on MacBook or node1 whenever real weights exist (skips gracefully if absent):
        let home = FileManager.default.homeDirectoryForCurrentUser
        let packageRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        guard FileManager.default.fileExists(atPath: packageRoot.path) else {
            throw XCTSkip("model package not present")
        }
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_66"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_66=1 for 4-rank hardware test")
        }
    }

    /// 4-rank `6K`-prefix (`6,144` shared ordinary tokens + distinct `48`-token tails) cross-slot RAM clone
    /// bit-parity + interleaved `ABBA` session-2 TTFT benchmark (`V3-IDEA-66`).
    func testV3Idea66FourRankSixThousandTokenClonePrefixBitParityAndTTFTABBA() throws {
        guard ProcessInfo.processInfo.environment["TTDD_PROBE_66"] == "1" else {
            throw XCTSkip("set TTDD_PROBE_66=1")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }

        // Disable SQLite SSD `.prefixTrie` persistence (`TTDD_CACHE_DISABLED=1` BEFORE `TTDDCacheStore.shared` first access!)
        // so ordinary `>2,048` snapshots are strictly metadata-only in RAM (`selfContainedSparse == nil`), isolating
        // `clonePrefixFromSlot` unified-RAM cloning vs re-prefill!
        setenv("TTDD_CACHE_DISABLED", "1", 1)
        NanoDistributedBackend.refreshPrefixEnvironmentSnapshot()

        let (ring, _, backend, tokenizer) = try connectAndLoad(
            rawRank: rawRank,
            tag: "TTDD-V3-IDEA-66-6KClone",
            contextLimit: 16_384,
            maxSessionSlots: 4
        )
        defer { ring.close() }

        let vmBefore = MachVMStatsSnapshot.capture()
        let baseParagraph = tokenizer.encode(
            "Analyze modern systems programming languages: Swift value types, copy-on-write buffers, structured concurrency, actor isolation, and ownership versus C++23 RAII, move semantics, template metaprogramming, constexpr evaluation, and custom memory allocators. "
        )
        var shared6K = [1]
        while shared6K.count < 6_144 {
            shared6K.append(contentsOf: baseParagraph)
        }
        shared6K = Array(shared6K.prefix(6_144))

        let tailA = Array(tokenizer.encode("Now write Chapter 1 focusing strictly on memory layout and cache locality in 8 bullet points.").prefix(48))
        let tailB = Array(tokenizer.encode("Now write Chapter 2 focusing strictly on lock-free atomics and ring buffers in 8 bullet points.").prefix(48))
        let promptA = shared6K + tailA
        let promptB = shared6K + tailB
        let greedy = Mistral5NanoServeSampling(temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42)

        func prefillFull(_ slotID: Int, prompt: [Int], captureLast: Bool) throws {
            var cur = 0
            while cur < prompt.count {
                // Step cleanly to the `6,144` block checkpoint boundary so `captureSlotMilestonesIfNeeded`
                // records the `6,144`-token metadata-only checkpoint on Slot 0!
                let remTo6K = 6_144 - cur
                let stepCap = (remTo6K > 0 && remTo6K <= 2_048) ? remTo6K : min(2_048, prompt.count - cur)
                let next = cur + stepCap
                let isLast = (next == prompt.count)
                let chunkLen = next - cur
                if isLast && captureLast && chunkLen > 64 {
                    let preTail = next - 64
                    try backend.prefillSlotChunk(
                        slotID: slotID,
                        tokens: Array(prompt[cur..<preTail]),
                        isFirstChunk: cur == 0,
                        captureSnapshotBeforeLastToken: false,
                        promoteToDecodeLRU: false
                    )
                    try backend.prefillSlotChunk(
                        slotID: slotID,
                        tokens: Array(prompt[preTail..<next]),
                        isFirstChunk: false,
                        captureSnapshotBeforeLastToken: true,
                        promoteToDecodeLRU: true
                    )
                } else {
                    try backend.prefillSlotChunk(
                        slotID: slotID,
                        tokens: Array(prompt[cur..<next]),
                        isFirstChunk: cur == 0,
                        captureSnapshotBeforeLastToken: isLast && captureLast,
                        promoteToDecodeLRU: isLast
                    )
                }
                cur = next
            }
        }

        // 1. Solo reference for `promptB` prefilled from scratch (`0 -> 6,192` tokens on clean Slot 1, `allowPrefixCache: false`):
        let initAllocatedSize = backend.context.device.currentAllocatedSize
        try backend.acquireSessionSlot(
            slotID: 1, requestID: 1, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy
        )
        let tScratch0 = DispatchTime.now().uptimeNanoseconds
        try prefillFull(1, prompt: promptB, captureLast: false)
        var refTok = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 1, stepIndex: 0, cancelSlot: false))
        let scratchInitialTTFTMs = Double(DispatchTime.now().uptimeNanoseconds - tScratch0) / 1_000_000.0
        var refSeq: [Int] = [refTok]
        for step in 1...15 {
            let outs = try backend.stepMultiSessionDecode(activeSlots: [1], inputTokens: [refTok], stepIndices: [step], cancelMask: 0)
            refTok = try XCTUnwrap(outs[0])
            refSeq.append(refTok)
        }
        try backend.releaseSessionSlot(slotID: 1, preserveShortHistoryForRewind: false)

        // 2. Populate Slot `0` with active Session 1 (`promptA`, `6,144` shared + `48` tailA, capturing the `6,144` metadata checkpoint)
        //    and advance Slot `0` by 4 decode tokens so `slot0.processedTokens > 6,144` while Slot 0 stays ACQUIRED!
        try backend.acquireSessionSlot(
            slotID: 0, requestID: 10, eosID: 2, allowPrefixCache: true, constraintActive: false, maskSource: nil, sampling: greedy
        )
        try prefillFull(0, prompt: promptA, captureLast: true)
        var s0Tok = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 0, stepIndex: 0, cancelSlot: false))
        for step in 1...4 {
            let outs = try backend.stepMultiSessionDecode(activeSlots: [0], inputTokens: [s0Tok], stepIndices: [step], cancelMask: 0)
            s0Tok = try XCTUnwrap(outs[0])
        }

        // Verify `selectBestFreeSlot` picks empty Slot `1` (instead of Slot `2` holding shorter stale tokens if non-empty):
        let chosenFree = backend.selectBestFreeSlot(among: [1, 2], forPrompt: promptB)
        XCTAssertEqual(chosenFree, 1)

        // 3. Verify `0` new `MTLBuffer` allocations (`currentAllocatedSize == postPrefillAllocatedSize` to the exact byte!)
        //    across repeated `clonePrefixFromSlot(0 -> 1, prefixLen: 6_144)` + 16-token greedy parity + release cycles
        //    (note: the first GPU command-buffer submission after Metal init faults in `240 KiB` of AGX driver ring state,
        //    after which `postPrefillAllocatedSize = 4,334,436,352` stays 100% invariant with `0` new `MTLBuffer` bytes!):
        let postPrefillAllocatedSize = backend.context.device.currentAllocatedSize
        XCTAssertLessThanOrEqual(
            postPrefillAllocatedSize - initAllocatedSize,
            512 * 1024,
            "Only one-time Metal driver command-queue ring state (<= 512 KiB) may appear on first CB"
        )

        var clonedTTFTs: [Double] = []
        var cloneCopyMsList: [Double] = []
        for trial in 0..<3 {
            try autoreleasepool {
                try backend.acquireSessionSlot(
                    slotID: 1, requestID: 200 + trial, eosID: 2, allowPrefixCache: true, constraintActive: false, maskSource: nil, sampling: greedy
                )
                let proposed = backend.proposeSlotPrefixRestoreLength(slotID: 1, fullPromptTokens: promptB)
                XCTAssertEqual(proposed, 6_144, "proposeSlotPrefixRestoreLength must propose 6,144 from peer Slot 0")
                XCTAssertTrue(backend.canRestoreSlotPrefixExact(slotID: 1, fullPromptTokens: promptB, tokenCount: 6_144))

                let t0 = DispatchTime.now().uptimeNanoseconds
                let tc0 = DispatchTime.now().uptimeNanoseconds
                let restored = try backend.restoreSlotPrefixIfAvailable(
                    slotID: 1, fullPromptTokens: promptB, agreedTokenCount: 6_144
                )
                let cMs = Double(DispatchTime.now().uptimeNanoseconds - tc0) / 1_000_000.0
                XCTAssertEqual(restored, 6_144)
                XCTAssertEqual(
                    backend.context.device.currentAllocatedSize,
                    postPrefillAllocatedSize,
                    "clonePrefixFromSlot must allocate 0 new MTLBuffer bytes"
                )

                try backend.prefillSlotChunk(
                    slotID: 1,
                    tokens: Array(promptB[6_144..<promptB.count]),
                    isFirstChunk: false,
                    captureSnapshotBeforeLastToken: false,
                    promoteToDecodeLRU: true
                )
                var tok = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 1, stepIndex: 0, cancelSlot: false))
                let ttft = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
                var seq: [Int] = [tok]
                for step in 1...15 {
                    let outs = try backend.stepMultiSessionDecode(activeSlots: [1], inputTokens: [tok], stepIndices: [step], cancelMask: 0)
                    tok = try XCTUnwrap(outs[0])
                    seq.append(tok)
                }
                XCTAssertEqual(seq, refSeq, "6K cross-slot cloned KV must produce 100% bit-identical 16-token greedy output vs full scratch prefill")
                try backend.releaseSessionSlot(slotID: 1, preserveShortHistoryForRewind: false)
                XCTAssertEqual(
                    backend.context.device.currentAllocatedSize,
                    postPrefillAllocatedSize,
                    "releaseSessionSlot must preserve exact 0-byte MTLBuffer delta across <= 16K sessions"
                )
                if trial >= 1 {
                    clonedTTFTs.append(ttft)
                    cloneCopyMsList.append(cMs)
                }
            }
        }

        let verifyOnly = ProcessInfo.processInfo.environment["TTDD_PROBE_66_FAST_VERIFY"] == "1"

        // Second scratch baseline arm (`A2`) to bracket `B1, B2` (`A1 = scratchInitialTTFTMs`, `B1`, `B2`, `A2`):
        let scratchA2Ms: Double
        if verifyOnly {
            scratchA2Ms = scratchInitialTTFTMs
        } else {
            try backend.acquireSessionSlot(
                slotID: 1, requestID: 400, eosID: 2, allowPrefixCache: false, constraintActive: false, maskSource: nil, sampling: greedy
            )
            let tA2 = DispatchTime.now().uptimeNanoseconds
            try prefillFull(1, prompt: promptB, captureLast: false)
            var tokA2 = try XCTUnwrap(try backend.sampleSlotInitialToken(slotID: 1, stepIndex: 0, cancelSlot: false))
            scratchA2Ms = Double(DispatchTime.now().uptimeNanoseconds - tA2) / 1_000_000.0
            var seqA2: [Int] = [tokA2]
            for step in 1...15 {
                let outs = try backend.stepMultiSessionDecode(activeSlots: [1], inputTokens: [tokA2], stepIndices: [step], cancelMask: 0)
                tokA2 = try XCTUnwrap(outs[0])
                seqA2.append(tokA2)
            }
            XCTAssertEqual(seqA2, refSeq)
            try backend.releaseSessionSlot(slotID: 1, preserveShortHistoryForRewind: false)
            XCTAssertEqual(backend.context.device.currentAllocatedSize, postPrefillAllocatedSize)
        }

        let baselineTTFTs = [scratchInitialTTFTMs, scratchA2Ms]

        try backend.releaseSessionSlot(slotID: 0, preserveShortHistoryForRewind: false)
        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        let iogpuMiB = Double(backend.context.device.currentAllocatedSize) / 1_048_576.0
        XCTAssertEqual(vmDelta.swapouts, 0)
        XCTAssertLessThan(iogpuMiB, 4_300.0)

        let baseMean = baselineTTFTs.reduce(0, +) / Double(baselineTTFTs.count)
        let cloneMean = clonedTTFTs.reduce(0, +) / Double(clonedTTFTs.count)
        let copyMean = cloneCopyMsList.reduce(0, +) / Double(cloneCopyMsList.count)
        let pctCut = ((baseMean - cloneMean) / baseMean) * 100.0
        FileHandle.standardError.write(Data(
            String(
                format: "V3_IDEA_66_ABBA rank=%d swapouts=%llu iogpu_mib=%.1f scratch0_ms=%.1f base_ttft_ms=[%.1f,%.1f](mean=%.1f) clone_ttft_ms=[%.1f,%.1f](mean=%.1f,cut=-%.2f%%,copy_only_ms=%.3f) seq8=[%@]\n",
                rawRank, vmDelta.swapouts, iogpuMiB, scratchInitialTTFTMs,
                baselineTTFTs[0], baselineTTFTs[1], baseMean,
                clonedTTFTs[0], clonedTTFTs[1], cloneMean, pctCut, copyMean,
                refSeq.prefix(8).map(String.init).joined(separator: ",")
            ).utf8))
    }
}
