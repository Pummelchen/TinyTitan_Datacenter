import Core
import Darwin
import Foundation
import Metal
import MetalBackend
import Package
import Runtime
import Transport

/// Per-session sequence state for Phase 2 (`Milestones M1–M5`) 4-Session Continuous Batching on `NanoDistributedBackend`.
///
/// Four independent `NanoSessionSlot` instances (`slotID in 0..<4`) share ONE `NanoTrunkSlab`, ONE `NanoExpertResidency`
/// (`expertSlab` + `POSIXExpertVictimCache` + `NVMeSliceReader`), and ONE `NanoSessionState` compute scratch arena:
/// - **Slot `0`** aliases `backend.state`'s GDP conv/recurrent buffers and `NanoSparseKVStore`/`Mistral5NanoIndexerKeyStorage`
///   instances (`0` extra `MTLBuffer` bytes!), so `D = 1` on Slot `0` has `0.0` overhead.
/// - **Slots `1..3`** allocate only their per-sequence GDP conv/recurrent states (`6.38 MiB/slot`), `NanoSparseKVStore`
///   (`slotID: s`, default `4,096` owned rows/rank in `8`-bit `q8Group64` = `16,384` global hot rows/slot [`8,192` / `32,768`
///   when `TTDD_NANO_KV_EXPAND_HOT=1`; `1,024` / `4,096` in `bf16` or default `q4Group64`] + `<= 1M` `F_NOCACHE` SSD spill),
///   demand-grown `Mistral5NanoIndexerKeyStorage` (auto-trimmed back to `1,024` rows on `releaseSlot`!), and `18 KiB`
///   BF16 `wideStreamsBuf` — keeping all 4 active sessions under `~4,244 MiB` `IOGPU` (`< 4,342 MiB` cliff, `0` swap!).
///
/// ### Concurrency & Thread-Confinement Contract (`NB-88`)
/// `NanoSessionSlot` is `@unchecked Sendable` only so an initialized `[NanoSessionSlot]` array can cross from the
/// startup thread to the single dedicated inference/scheduler thread (`MistralContinuousFourScheduler.loop` on Rank 0,
/// `MistralContinuousFourScheduler.runWorkerLoop` on Ranks 1–3). Once running, all mutable slot and engine state MUST
/// be accessed exclusively from that single owner thread (`assertOwnerThread()`).
public final class NanoSessionSlot: @unchecked Sendable {
    public static let maxSlots = 4
    /// Default serving concurrency: main coding session + one agent session.
    /// Override with `TTDD_NANO_MAX_SESSIONS=1...4`.
    public static let defaultMaxSessions = 2

    public static func resolvedMaxSessions(
        override: Int? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        let requested = override
            ?? Int(environment["TTDD_NANO_MAX_SESSIONS"] ?? "")
            ?? defaultMaxSessions
        return max(1, min(maxSlots, requested))
    }

    private let ownerLock = NSLock()
    private var ownerThread: ObjectIdentifier?

    /// Verifies single-scheduler-thread confinement in debug and release assertions (`NB-88`).
    /// The first thread to touch the slot after creation/reset becomes the bound owner thread.
    public func assertOwnerThread(function: StaticString = #function) {
        let current = ObjectIdentifier(Thread.current)
        ownerLock.lock()
        if let existing = ownerThread {
            ownerLock.unlock()
            precondition(
                existing == current,
                "NanoSessionSlot[\(slotID)] concurrent cross-thread mutation in \(function)")
        } else {
            ownerThread = current
            ownerLock.unlock()
        }
    }

    /// Releases thread ownership binding when a scheduler loop hands off or resets in unit tests.
    public func unbindOwnerThread() {
        ownerLock.lock()
        ownerThread = nil
        ownerLock.unlock()
    }

    public let slotID: Int
    public let gdpQConvStates: [Int: MTLBuffer]
    public let gdpKConvStates: [Int: MTLBuffer]
    public let gdpVConvStates: [Int: MTLBuffer]
    public let gdpRecurrentStates: [Int: MTLBuffer]
    public let sparseKVStores: [Int: NanoSparseKVStore]
    public let sparseIndexerKeys: [Int: Mistral5NanoIndexerKeyStorage]
    /// Persistent `[3 x 3072]` BF16 (`18,432 B`) wide residual stream for this session slot between chunks/decode steps.
    public let wideStreamsBuf: MTLBuffer

    public internal(set) var isAcquired: Bool = false
    public internal(set) var needsFreshResetIfNoRestore: Bool = true
    public internal(set) var requestID: Int = 0
    public internal(set) var eosID: Int = 2
    public internal(set) var allowPrefixCache: Bool = true
    public internal(set) var constraintActive: Bool = false
    public var tokenMaskSource: (any DistributedTokenMaskSource)?
    public internal(set) var baseSampling = Mistral5NanoServeSampling(
        temperature: 1.0, topK: nil, topP: 1.0, minP: 0.005, seed: 0
    )
    public internal(set) var processedTokens: Int = 0
    public internal(set) var processedTokenHistory: [Int] = []
    public internal(set) var lastTokenLogprob: Double?
    public internal(set) var lastTopLogprobs: [(token: Int, logprob: Double)] = []

    private init(
        slotID: Int,
        gdpQConvStates: [Int: MTLBuffer],
        gdpKConvStates: [Int: MTLBuffer],
        gdpVConvStates: [Int: MTLBuffer],
        gdpRecurrentStates: [Int: MTLBuffer],
        sparseKVStores: [Int: NanoSparseKVStore],
        sparseIndexerKeys: [Int: Mistral5NanoIndexerKeyStorage],
        wideStreamsBuf: MTLBuffer
    ) {
        self.slotID = slotID
        self.gdpQConvStates = gdpQConvStates
        self.gdpKConvStates = gdpKConvStates
        self.gdpVConvStates = gdpVConvStates
        self.gdpRecurrentStates = gdpRecurrentStates
        self.sparseKVStores = sparseKVStores
        self.sparseIndexerKeys = sparseIndexerKeys
        self.wideStreamsBuf = wideStreamsBuf
    }

    /// Minimum baseline capacity (`4,096` owned rows/rank = `16,384` global tokens = `16K`) retained by
    /// `Mistral5NanoIndexerKeyStorage` across `resetAndTrimStates()` so `<= 16K` cross-slot prefix clones
    /// (`V3-IDEA-66`) and multi-turn agent sessions reuse preallocated `MTLBuffer`s with **zero** post-init
    /// `MTLBuffer` churn, while ultra-long `> 16K .. 1M` sessions still trim back down to `<= 8 MiB/slot` on release!
    public static let baselineIndexerRowsPerRank = 4_096

    public static func makeFourSlots(
        slot0State: NanoSessionState,
        device: MTLDevice,
        geometry: Mistral5NanoModelGeometry,
        rank: Int,
        worldSize: Int,
        kvDirectory: URL,
        contextLimit: Int,
        kvCompressionMode: NanoKVCompressionMode = .q8Group64,
        context: MetalContext?,
        maxSessions: Int? = nil
    ) throws -> [NanoSessionSlot] {
        let slotCount = NanoSessionSlot.resolvedMaxSessions(override: maxSessions)
        func alloc(_ bytes: Int, label: String) throws -> MTLBuffer {
            let aligned = max(16, (bytes + 15) & ~15)
            let buf: MTLBuffer
            if let context {
                buf = try context.makeSharedBuffer(byteCount: aligned, pinResident: false, allowHeap: false)
            } else {
                guard let raw = device.makeBuffer(length: aligned, options: .storageModeShared) else {
                    throw Mistral5NanoMetalError.invalidBuffer("cannot allocate \(label) (\(bytes) B)")
                }
                buf = raw
            }
            memset(buf.contents(), 0, buf.length)
            return buf
        }

        let wideBytes = 3 * Mistral5NanoModelGeometry.hiddenSize * 2
        let slot0Wide = try alloc(wideBytes, label: "slot0.wideStreams")
        var slots: [NanoSessionSlot] = [
            NanoSessionSlot(
                slotID: 0,
                gdpQConvStates: slot0State.gdpQConvStates,
                gdpKConvStates: slot0State.gdpKConvStates,
                gdpVConvStates: slot0State.gdpVConvStates,
                gdpRecurrentStates: slot0State.gdpRecurrentStates,
                sparseKVStores: slot0State.sparseKVStores,
                sparseIndexerKeys: slot0State.sparseIndexerKeys,
                wideStreamsBuf: slot0Wide
            )
        ]

        let maxOwnedRows = NanoSharedKV.localRows(contextLimit: contextLimit, worldSize: worldSize)
        let expandHot = NanoQualityLossProfile.shouldExpandKVHotWindow(kvMode: kvCompressionMode)
        // Two-session default (main + one agent): give each slot the full 16,384 owned-row/rank
        // (= 64K global-token) q8 hot ring without allocating unused slots 2..3. Four-session
        // overrides retain the prior 8,192-row (32K global-token) hot ring.
        let twoSessionHot = expandHot && slotCount <= 2
        let defaultSlotHot: Int
        switch kvCompressionMode {
        case .q8Group64:
            defaultSlotHot = expandHot ? (twoSessionHot ? 16_384 : 8_192) : 4_096
        case .q4Group64:
            defaultSlotHot = expandHot ? (twoSessionHot ? 8_192 : 4_096) : 1_024
        case .bf16:
            defaultSlotHot = 1_024
        }
        let diskOnlyKV = ProcessInfo.processInfo.environment["TTDD_NANO_KV_DISK_ONLY"] == "1"
        let envSlotHot = Int(ProcessInfo.processInfo.environment["TTDD_NANO_SLOT_KV_HOT"] ?? "") ?? defaultSlotHot
        var slotHotCap = 512
        if diskOnlyKV {
            slotHotCap = 1
        } else {
            while slotHotCap < min(16_384, max(512, envSlotHot)) {
                slotHotCap <<= 1
            }
        }

        for s in 1..<slotCount {
            var qConvs: [Int: MTLBuffer] = [:]
            var kConvs: [Int: MTLBuffer] = [:]
            var vConvs: [Int: MTLBuffer] = [:]
            var recs: [Int: MTLBuffer] = [:]
            var kvStores: [Int: NanoSparseKVStore] = [:]
            var idxStores: [Int: Mistral5NanoIndexerKeyStorage] = [:]

            for block in geometry.blocks {
                switch block.mixer {
                case .gdp:
                    qConvs[block.block] = try alloc(768 * 3 * 4, label: "s\(s).gdp.q.\(block.block)")
                    kConvs[block.block] = try alloc(2_304 * 3 * 4, label: "s\(s).gdp.k.\(block.block)")
                    vConvs[block.block] = try alloc(1_152 * 3 * 4, label: "s\(s).gdp.v.\(block.block)")
                    recs[block.block] = try alloc(6 * 128 * 64 * 4, label: "s\(s).gdp.r.\(block.block)")
                case .sparseMQA:
                    kvStores[block.block] = try NanoSparseKVStore(
                        device: device,
                        directory: kvDirectory,
                        blockIndex: block.block,
                        rank: rank,
                        maximumOwnedRows: maxOwnedRows,
                        hotCapacity: slotHotCap,
                        slotID: s,
                        compressionMode: kvCompressionMode,
                        context: context
                    )
                    idxStores[block.block] = try Mistral5NanoIndexerKeyStorage(
                        device: device,
                        maximumRows: maxOwnedRows,
                        initialCapacity: min(maxOwnedRows, baselineIndexerRowsPerRank),
                        context: context
                    )
                }
            }
            let wBuf = try alloc(wideBytes, label: "slot\(s).wideStreams")
            slots.append(
                NanoSessionSlot(
                    slotID: s,
                    gdpQConvStates: qConvs,
                    gdpKConvStates: kConvs,
                    gdpVConvStates: vConvs,
                    gdpRecurrentStates: recs,
                    sparseKVStores: kvStores,
                    sparseIndexerKeys: idxStores,
                    wideStreamsBuf: wBuf
                ))
        }
        return slots
    }

    public func resetAndTrimStates() throws {
        assertOwnerThread()
        for buf in gdpQConvStates.values { memset(buf.contents(), 0, buf.length) }
        for buf in gdpKConvStates.values { memset(buf.contents(), 0, buf.length) }
        for buf in gdpVConvStates.values { memset(buf.contents(), 0, buf.length) }
        for buf in gdpRecurrentStates.values { memset(buf.contents(), 0, buf.length) }
        for store in sparseKVStores.values { store.reset() }
        for idxStore in sparseIndexerKeys.values {
            try idxStore.resetAndTrim(baselineRows: Self.baselineIndexerRowsPerRank)
        }
        memset(wideStreamsBuf.contents(), 0, wideStreamsBuf.length)
        processedTokens = 0
        processedTokenHistory.removeAll(keepingCapacity: true)
        lastTokenLogprob = nil
        lastTopLogprobs.removeAll(keepingCapacity: true)
        constraintActive = false
        tokenMaskSource = nil
    }
}

// MARK: - Phase 2 (`Milestones M1–M5`) Multi-Session Execution on `NanoDistributedBackend`

extension NanoDistributedBackend {
    public var hasMultiSessionSlots: Bool {
        sessionSlotsStorage != nil
    }

    /// Number of allocated serving session slots (default 2; legacy override up to 4).
    public var sessionSlotCount: Int {
        sessionSlotsStorage?.count ?? 1
    }

    /// Lazily enables the configured session slots if `init` was invoked without `enableMultiSessionSlots: true` (e.g. unit tests).
    public func ensureMultiSessionSlotsEnabled() throws {
        if sessionSlotsStorage != nil { return }
        sessionSlotsStorage = try NanoSessionSlot.makeFourSlots(
            slot0State: state,
            device: context.device,
            geometry: geometry,
            rank: rank,
            worldSize: worldSize,
            kvDirectory: kvDirectoryURL,
            contextLimit: state.contextLimit,
            kvCompressionMode: qualityProfile.kvMode,
            context: context
        )
        context.commitResidencySet()
    }

    public func sessionSlot(_ slotID: Int) throws -> NanoSessionSlot {
        guard let slots = sessionSlotsStorage, slotID >= 0, slotID < slots.count else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid or uninitialized NanoSessionSlot \(slotID)")
        }
        let slot = slots[slotID]
        slot.assertOwnerThread()
        return slot
    }

    /// Prefix-affinity sticky slot picker (`Milestone M1.2` + `V3-IDEA-66`):
    /// Selects the free slot `s` in `freeSlotIDs` that maximizes warm in-place KV rewind (or avoids overwriting
    /// a `> 2,048`-token source slot so `clonePrefixFromSlot` can clone its prefix into an empty slot in `< 2 ms`!):
    /// 1) Longest matching `slot.processedTokenHistory` prefix strictly exceeding `pinnedSystemPrefixMilestone` (`> 896` tokens,
    ///    preserving multi-turn agent histories up to `16K+` tokens in place with `0` extra RAM!).
    /// 2) An empty slot (`processedTokens == 0`, preferring `slot 0` for the zero-overhead `D = 1` fast path, or a free
    ///    non-source slot when an active/preserved peer slot holds a `> 2,048`-token shared prefix that `clonePrefixFromSlot`
    ///    can copy directly in unified RAM without re-prefill!).
    /// 3) Otherwise, the free slot with the shortest retained history (preferring `slot 0` on ties).
    public func selectBestFreeSlot(among freeSlotIDs: [Int], forPrompt prompt: [Int]) -> Int {
        guard !freeSlotIDs.isEmpty else { return 0 }
        guard let slots = sessionSlotsStorage else { return freeSlotIDs[0] }
        let maxMatch = max(0, prompt.count - 1)
        // Align baseline directly with `pinnedSystemPrefixMilestone` (`V3-IDEA-66`):
        // require a prefix match strictly longer than `pinnedSystemPrefixMilestone` (or `> 15` when unpinned)
        // so multi-turn continuations reuse their warm slot in place, while requests diverging right after the
        // shared system prompt pick a separate empty slot instead of evicting an active conversation's history!
        let pinnedBaseline = min(
            NanoDistributedBackend.pinnedSystemPrefixMilestone,
            NanoDistributedBackend.pinnedPrefixMilestones.min() ?? NanoDistributedBackend.pinnedSystemPrefixMilestone
        )
        var bestInPlaceSlot: Int?
        var bestInPlaceLen = pinnedBaseline > 0 ? pinnedBaseline : 15
        for sid in freeSlotIDs where sid >= 0 && sid < slots.count {
            let hist = slots[sid].processedTokenHistory
            guard hist.count > bestInPlaceLen else { continue }
            let limit = min(maxMatch, hist.count)
            var common = 0
            while common < limit && hist[common] == prompt[common] {
                common += 1
            }
            if common > bestInPlaceLen {
                bestInPlaceLen = common
                bestInPlaceSlot = sid
            }
        }
        if let bestInPlaceSlot {
            return bestInPlaceSlot
        }
        for sid in freeSlotIDs where sid >= 0 && sid < slots.count && slots[sid].processedTokens == 0 {
            return sid
        }
        return freeSlotIDs.min { lhs, rhs in
            let lCount = (lhs >= 0 && lhs < slots.count) ? slots[lhs].processedTokens : 0
            let rCount = (rhs >= 0 && rhs < slots.count) ? slots[rhs].processedTokens : 0
            if lCount != rCount { return lCount < rCount }
            return lhs < rhs
        } ?? freeSlotIDs[0]
    }

    /// Acquires `slotID` (`0..<4`) for a new concurrent request across all 4 ranks in lockstep.
    /// Note: When `!allowPrefixCache` (or before `prefillSlotChunk` runs without `restoreSlotPrefixIfAvailable`),
    /// callers that bypass `restoreSlotPrefixIfAvailable` must still start from a clean slot (`needsResetBeforeFirstChunk = true`)!
    public func acquireSessionSlot(
        slotID: Int,
        requestID: Int,
        eosID: Int,
        allowPrefixCache: Bool,
        constraintActive: Bool,
        maskSource: (any DistributedTokenMaskSource)? = nil,
        sampling: Mistral5NanoServeSampling
    ) throws {
        try ensureMultiSessionSlotsEnabled()
        let slot = try sessionSlot(slotID)
        if slotID == 0 {
            try flushDeferredFinalTailIfNeeded()
            // Sync `slot0`'s cursor with `backend.processedTokens` in case single-stream `prefill`/`advanceSingleToken`
            // ran on `backend.state` right before `acquireSessionSlot(slotID: 0)`!
            slot.processedTokens = processedTokens
            slot.processedTokenHistory = processedTokenHistory
        }
        slot.isAcquired = true
        slot.needsFreshResetIfNoRestore = true
        slot.requestID = requestID
        slot.eosID = eosID
        slot.allowPrefixCache = allowPrefixCache
        slot.constraintActive = constraintActive
        slot.tokenMaskSource = constraintActive ? maskSource : nil
        slot.baseSampling = sampling
        slot.lastTokenLogprob = nil
        slot.lastTopLogprobs.removeAll(keepingCapacity: true)
    }

    /// Releases `slotID` (`0..<4`) on EOS, `max_tokens`, or per-slot client disconnect, trimming any demand-grown
    /// indexer buffers back down to `1,024` baseline rows while preserving slot `0..3`'s KV history when `< 32K`
    /// for potential in-place prefix rewind on the next request to that slot!
    public func releaseSessionSlot(slotID: Int, preserveShortHistoryForRewind: Bool = true) throws {
        let slot = try sessionSlot(slotID)
        if slotID == 0 {
            try? flushDeferredFinalTailIfNeeded()
            tokenMaskActive = false
            tokenMaskSource = nil
        }
        if preserveShortHistoryForRewind, slot.allowPrefixCache, isPrefixCacheEnabled,
            slot.processedTokens >= 15, slot.processedTokens <= 16_384
        {
            // Turn-end metadata-only snapshot: keeps GDP/wide/cursor state in bounded RAM so a
            // follow-up turn can rewind the preserved slot KV history in O(1) without SSD reload.
            captureSlotPrefixSnapshot(slot: slot)
        }
        slot.isAcquired = false
        slot.constraintActive = false
        slot.tokenMaskSource = nil
        slot.lastTokenLogprob = nil
        slot.lastTopLogprobs.removeAll(keepingCapacity: true)
        try? v2TraceRecorder?.flush()
        if !preserveShortHistoryForRewind || slot.processedTokens > 16_384 {
            try slot.resetAndTrimStates()
            if slotID == 0 {
                processedTokens = 0
                processedTokenHistory.removeAll(keepingCapacity: true)
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
                mtpDraftEngine?.reset()
            }
        }
    }

    /// Finds another active or preserved peer slot `sourceSlotID != targetSlotID` whose `processedTokenHistory`
    /// still monotonically extends `snap.tokenIDs` (`prefixLen == snap.tokenIDs.count`) with all `sparseOwnedCounts`
    /// and `sparseReplicatedCounts` intact in `sourceSlot`'s preallocated KV & indexer rings (`V3-IDEA-66`).
    private func findCrossSlotCloneSource(
        for snap: NanoPrefixCacheSnapshot,
        excluding targetSlotID: Int
    ) -> NanoSessionSlot? {
        guard let slots = sessionSlotsStorage else { return nil }
        let len = snap.tokenIDs.count
        guard len > 0 else { return nil }
        for peer in slots where peer.slotID != targetSlotID {
            guard peer.processedTokenHistory.count >= len,
                peer.processedTokenHistory.starts(with: snap.tokenIDs)
            else { continue }
            var cursorOK = true
            var sIdx = 0
            for block in geometry.blocks where block.mixer == .sparseMQA {
                guard sIdx < snap.sparseOwnedCounts.count,
                    sIdx < snap.sparseReplicatedCounts.count,
                    let kv = peer.sparseKVStores[block.block],
                    let idxStore = peer.sparseIndexerKeys[block.block],
                    kv.localCount >= snap.sparseOwnedCounts[sIdx],
                    kv.allVisibleCount >= snap.sparseReplicatedCounts[sIdx],
                    idxStore.count >= snap.sparseOwnedCounts[sIdx]
                else {
                    cursorOK = false
                    break
                }
                sIdx += 1
            }
            if cursorOK && sIdx == snap.sparseOwnedCounts.count {
                return peer
            }
        }
        return nil
    }

    /// Clones an exact `prefixLen`-token prefix (`> 2,048 .. 16,384+` tokens) directly from `sourceSlot`'s
    /// preallocated unified-RAM KV/indexer rings (plus exact `prefixLen` GDP/wide state from an in-RAM metadata
    /// snapshot or `sourceSlot`'s live buffers when `sourceSlot.processedTokens == prefixLen`) into `targetSlot`
    /// on the single scheduler owner thread (`V3-IDEA-66`, `0` new `MTLBuffer` allocations, `< 2 ms` RAM `memcpy`!).
    @discardableResult
    public func clonePrefixFromSlot(
        sourceSlot sourceSlotID: Int,
        targetSlot targetSlotID: Int,
        prefixLen: Int
    ) throws -> Int {
        try ensureMultiSessionSlotsEnabled()
        let src = try sessionSlot(sourceSlotID)
        let dst = try sessionSlot(targetSlotID)
        guard prefixLen > 0, prefixLen <= src.processedTokenHistory.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "clonePrefixFromSlot invalid prefixLen=\(prefixLen) (source slot \(sourceSlotID) has \(src.processedTokenHistory.count) tokens)"
            )
        }
        if sourceSlotID == 0 || targetSlotID == 0 {
            try flushDeferredFinalTailIfNeeded()
        }
        if sourceSlotID == targetSlotID {
            let promptPrefix = Array(src.processedTokenHistory.prefix(prefixLen)) + [0]
            return try restoreSlotPrefixIfAvailable(
                slotID: targetSlotID,
                fullPromptTokens: promptPrefix,
                agreedTokenCount: prefixLen
            )
        }

        let targetPrefixTokens = Array(src.processedTokenHistory.prefix(prefixLen))
        let matchedSnap = prefixSnapshots.first {
            $0.tokenIDs.count == prefixLen
                && $0.tokenIDs == targetPrefixTokens
                && validateSnapshotShape($0, includeSelfContained: false)
        }
        let exactSourceCursor = (src.processedTokens == prefixLen && src.processedTokenHistory.count == prefixLen)
        guard matchedSnap != nil || exactSourceCursor else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "clonePrefixFromSlot requires either an in-RAM milestone snapshot at \(prefixLen) tokens or sourceSlot.processedTokens == \(prefixLen)"
            )
        }

        var gdpCursor = 0
        var sparseCursor = 0
        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                guard let dstQ = dst.gdpQConvStates[block.block],
                    let dstK = dst.gdpKConvStates[block.block],
                    let dstV = dst.gdpVConvStates[block.block],
                    let dstR = dst.gdpRecurrentStates[block.block]
                else {
                    throw Mistral5NanoMetalError.invalidBuffer("missing target GDP buffers on slot \(targetSlotID)")
                }
                if let snap = matchedSnap {
                    let g = snap.gdpSnapshots[gdpCursor]
                    gdpCursor += 1
                    guard g.qConv.count * 4 == dstQ.length,
                        g.kConv.count * 4 == dstK.length,
                        g.vConv.count * 4 == dstV.length,
                        g.recurrent.count * 4 == dstR.length
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer("GDP snapshot shape mismatch in clonePrefixFromSlot")
                    }
                    g.qConv.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(dstQ.contents(), b, dstQ.length) } }
                    g.kConv.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(dstK.contents(), b, dstK.length) } }
                    g.vConv.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(dstV.contents(), b, dstV.length) } }
                    g.recurrent.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(dstR.contents(), b, dstR.length) } }
                } else {
                    guard let srcQ = src.gdpQConvStates[block.block],
                        let srcK = src.gdpKConvStates[block.block],
                        let srcV = src.gdpVConvStates[block.block],
                        let srcR = src.gdpRecurrentStates[block.block]
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer("missing source GDP buffers on slot \(sourceSlotID)")
                    }
                    memcpy(dstQ.contents(), srcQ.contents(), dstQ.length)
                    memcpy(dstK.contents(), srcK.contents(), dstK.length)
                    memcpy(dstV.contents(), srcV.contents(), dstV.length)
                    memcpy(dstR.contents(), srcR.contents(), dstR.length)
                }
            case .sparseMQA:
                guard let srcKV = src.sparseKVStores[block.block],
                    let dstKV = dst.sparseKVStores[block.block],
                    let srcIdx = src.sparseIndexerKeys[block.block],
                    let dstIdx = dst.sparseIndexerKeys[block.block]
                else {
                    throw Mistral5NanoMetalError.invalidBuffer("missing sparse KV/indexer stores in clonePrefixFromSlot")
                }
                let owned: Int
                let rep: Int
                if let snap = matchedSnap {
                    owned = snap.sparseOwnedCounts[sparseCursor]
                    rep = snap.sparseReplicatedCounts[sparseCursor]
                    sparseCursor += 1
                } else {
                    owned = srcKV.localCount
                    rep = srcKV.allVisibleCount
                }
                try dstKV.clonePrefix(from: srcKV, ownedRows: owned, replicatedRows: rep)
                try dstIdx.clonePrefix(from: srcIdx, rowCount: owned)
            }
        }

        if let snap = matchedSnap {
            guard snap.finalWideStreamsBF16.count * 2 == dst.wideStreamsBuf.length else {
                throw Mistral5NanoMetalError.invalidBuffer("wide residual snapshot mismatch in clonePrefixFromSlot")
            }
            snap.finalWideStreamsBF16.withUnsafeBytes { raw in
                if let b = raw.baseAddress {
                    memcpy(dst.wideStreamsBuf.contents(), b, dst.wideStreamsBuf.length)
                }
            }
        } else {
            memcpy(dst.wideStreamsBuf.contents(), src.wideStreamsBuf.contents(), dst.wideStreamsBuf.length)
        }

        dst.processedTokens = prefixLen
        dst.processedTokenHistory = targetPrefixTokens
        dst.needsFreshResetIfNoRestore = false
        if targetSlotID == 0 {
            memcpy(state.wideStreamsBuf.contents(), dst.wideStreamsBuf.contents(), dst.wideStreamsBuf.length)
            deferredFinalTail = nil
            processedTokens = dst.processedTokens
            processedTokenHistory = dst.processedTokenHistory
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            if let mtp = mtpDraftEngine {
                if let snap = matchedSnap, let scMTP = snap.selfContainedMTP {
                    try mtp.restoreShortContextSnapshot(
                        cursor: scMTP.cursor,
                        replicatedK: scMTP.sparse.replicatedK,
                        replicatedV: scMTP.sparse.replicatedV,
                        ownedK: scMTP.sparse.ownedK,
                        ownedV: scMTP.sparse.ownedV,
                        indexerKeysData: scMTP.sparse.indexerKeys
                    )
                    mtpPendingEagleHiddens = scMTP.finalTargetHidden
                } else {
                    mtp.reset()
                    mtpDesyncFallbackCount &+= 1
                }
            }
        }
        return prefixLen
    }

    /// Cross-slot prefix-cache restore (`Milestone M1.2` + `V3-IDEA-66`):
    /// Any slot `0..<4` can restore:
    /// 1) its own in-place KV/indexer history via `O(1)` cursor `rewind`,
    /// 2) any ordinary `> 2,048..16,384`-token metadata-only snapshot whose KV/indexer prefix is still live in
    ///    another active or preserved peer slot via `clonePrefixFromSlot` (`< 2 ms` unified-RAM `memcpy`, `0` new `MTLBuffer`), OR
    /// 3) any self-contained snapshot in `prefixSnapshots` / SQLite `.prefixSnapshot` / `.prefixTrie`!
    private func isRestorableSlotPrefixSnapshot(
        _ snap: NanoPrefixCacheSnapshot, slot: NanoSessionSlot, slotID: Int,
        fullPromptTokens: [Int], maxRestorable: Int
    ) -> Bool {
        let len = snap.tokenIDs.count
        guard len > 0, len <= maxRestorable,
            Array(fullPromptTokens.prefix(len)) == snap.tokenIDs,
            validateSnapshotShape(snap, includeSelfContained: snap.selfContainedSparse != nil)
        else { return false }
        let canRewindSlot =
            len <= slot.processedTokenHistory.count
            && Array(slot.processedTokenHistory.prefix(len)) == snap.tokenIDs
        let canClonePeerSlot = findCrossSlotCloneSource(for: snap, excluding: slotID) != nil
        let canSelfContained = snap.selfContainedSparse != nil
        return canRewindSlot || canClonePeerSlot || canSelfContained
    }

    /// Local proposal for a fail-closed cross-rank prefix restore agreement.
    public func proposeSlotPrefixRestoreLength(
        slotID: Int, fullPromptTokens: [Int]
    ) -> Int {
        stagedExactPrefixSnapshot = nil
        stagedExactPrefixKind = nil
        guard let slot = try? sessionSlot(slotID), slot.allowPrefixCache,
            isPrefixCacheEnabled, fullPromptTokens.count >= 16
        else { return 0 }
        let maxRestorable = fullPromptTokens.count - 1
        let now = Date()
        var best = 0
        for snap in prefixSnapshots where snap.isPinned || now.timeIntervalSince(snap.createdAt) <= snap.ttlSeconds {
            guard isRestorableSlotPrefixSnapshot(
                snap, slot: slot, slotID: slotID,
                fullPromptTokens: fullPromptTokens, maxRestorable: maxRestorable)
            else { continue }
            best = max(best, snap.tokenIDs.count)
        }
        if let loaded = NanoPrefixCachePersistence.loadLongestEntry(
            promptTokens: fullPromptTokens, maxTokenCount: maxRestorable)
        {
            guard validateSnapshotShape(
                loaded.snapshot, includeSelfContained: loaded.snapshot.selfContainedSparse != nil)
            else {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: loaded.kind, key: loaded.key)
                return best
            }
            if isRestorableSlotPrefixSnapshot(
                loaded.snapshot, slot: slot, slotID: slotID,
                fullPromptTokens: fullPromptTokens, maxRestorable: maxRestorable)
            {
                if loaded.snapshot.tokenIDs.count >= best {
                    stagedExactPrefixSnapshot = loaded.snapshot
                    stagedExactPrefixKind = loaded.kind
                }
                best = max(best, loaded.snapshot.tokenIDs.count)
            }
        }
        // Also consider direct peer-slot exact-cursor matches (`sourceSlot.processedTokens <= maxRestorable`)
        // when no snapshot entry exists yet for `sourceSlot`'s current cursor (`V3-IDEA-66`):
        if let slots = sessionSlotsStorage {
            for peer in slots where peer.slotID != slotID {
                let len = peer.processedTokens
                guard len > best, len >= 15, len <= maxRestorable,
                    peer.processedTokenHistory.count == len,
                    Array(fullPromptTokens.prefix(len)) == peer.processedTokenHistory
                else { continue }
                best = len
            }
        }
        return best
    }

    /// Verifies this rank can restore exactly `tokenCount` tokens for the slot/prompt.
    public func canRestoreSlotPrefixExact(
        slotID: Int, fullPromptTokens: [Int], tokenCount: Int
    ) -> Bool {
        guard let slot = try? sessionSlot(slotID), slot.allowPrefixCache,
            isPrefixCacheEnabled, fullPromptTokens.count >= 16,
            tokenCount > 0, tokenCount <= fullPromptTokens.count - 1
        else { return false }
        let maxRestorable = fullPromptTokens.count - 1
        for snap in prefixSnapshots where snap.tokenIDs.count == tokenCount {
            if isRestorableSlotPrefixSnapshot(
                snap, slot: slot, slotID: slotID,
                fullPromptTokens: fullPromptTokens, maxRestorable: maxRestorable)
            {
                return true
            }
        }
        if let slots = sessionSlotsStorage {
            let prefixSlice = Array(fullPromptTokens.prefix(tokenCount))
            for peer in slots where peer.slotID != slotID {
                if peer.processedTokens == tokenCount,
                    peer.processedTokenHistory.count == tokenCount,
                    peer.processedTokenHistory == prefixSlice
                {
                    return true
                }
            }
        }
        guard let persistent = stagedOrLoadExactPrefixSnapshot(
            promptTokens: fullPromptTokens, tokenCount: tokenCount)
        else { return false }
        guard validateSnapshotShape(
            persistent, includeSelfContained: persistent.selfContainedSparse != nil)
        else {
            NanoPrefixCachePersistence.discardInvalidEntry(
                kind: stagedExactPrefixKind ?? .prefixSnapshot,
                key: TTDDCacheKey.prefixHash(tokenIDs: persistent.tokenIDs))
            return false
        }
        return isRestorableSlotPrefixSnapshot(
            persistent, slot: slot, slotID: slotID,
            fullPromptTokens: fullPromptTokens, maxRestorable: maxRestorable)
    }

    internal func resetSlotAfterFailedRestore(_ slot: NanoSessionSlot, slotID: Int) {
        stagedExactPrefixSnapshot = nil
        stagedExactPrefixKind = nil
        slot.needsFreshResetIfNoRestore = true
        try? slot.resetAndTrimStates()
        slot.processedTokens = 0
        slot.processedTokenHistory.removeAll(keepingCapacity: true)
        if slotID == 0 {
            deferredFinalTail = nil
            processedTokens = 0
            processedTokenHistory.removeAll(keepingCapacity: true)
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            mtpDraftEngine?.reset()
        }
    }

    @discardableResult
    public func restoreSlotPrefixIfAvailable(
        slotID: Int,
        fullPromptTokens: [Int],
        agreedTokenCount: Int? = nil
    ) throws -> Int {
        let slot = try sessionSlot(slotID)
        if slotID == 0 {
            try flushDeferredFinalTailIfNeeded()
        }
        func resetEmpty() {
            slot.needsFreshResetIfNoRestore = true
            try? slot.resetAndTrimStates()
            slot.processedTokens = 0
            slot.processedTokenHistory.removeAll(keepingCapacity: true)
            if slotID == 0 {
                deferredFinalTail = nil
                processedTokens = 0
                processedTokenHistory.removeAll(keepingCapacity: true)
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
                mtpDraftEngine?.reset()
            }
        }
        guard slot.allowPrefixCache, isPrefixCacheEnabled, fullPromptTokens.count >= 16 else {
            resetEmpty()
            return 0
        }

        var loadedPersistentIDs: [Int]?
        var loadedKind: TTDDCacheKind?
        var loadedKey: String?
        defer {
            prefixSnapshots.removeAll { snap in
                if let loadedPersistentIDs, snap.tokenIDs == loadedPersistentIDs,
                    snap.selfContainedSparse != nil
                {
                    return true
                }
                return false
            }
            stagedExactPrefixSnapshot = nil
            stagedExactPrefixKind = nil
        }
        if let agreedTokenCount, agreedTokenCount <= 0 {
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            resetEmpty()
            return 0
        }
        let now = Date()
        prefixSnapshots.removeAll { !$0.isPinned && now.timeIntervalSince($0.createdAt) > $0.ttlSeconds }
        let maxRestorable = fullPromptTokens.count - 1
        if let agreedTokenCount {
            if let persistent = stagedOrLoadExactPrefixSnapshot(
                promptTokens: fullPromptTokens, tokenCount: agreedTokenCount)
            {
                loadedPersistentIDs = persistent.tokenIDs
                loadedKind = stagedExactPrefixKind
                loadedKey = TTDDCacheKey.prefixHash(tokenIDs: persistent.tokenIDs)
                insertPrefixSnapshot(persistent, persist: false)
            }
        } else {
            let inMemoryBest = prefixSnapshots.reduce(into: 0) { best, snap in
                let len = snap.tokenIDs.count
                guard len > best, len <= maxRestorable,
                    Array(fullPromptTokens.prefix(len)) == snap.tokenIDs
                else { return }
                best = len
            }
            if inMemoryBest < maxRestorable,
                let loaded = NanoPrefixCachePersistence.loadLongestEntry(
                    promptTokens: fullPromptTokens, minTokenCount: inMemoryBest + 1,
                    maxTokenCount: maxRestorable)
            {
                loadedPersistentIDs = loaded.snapshot.tokenIDs
                loadedKind = loaded.kind
                loadedKey = loaded.key
                insertPrefixSnapshot(loaded.snapshot, persist: false)
            }
        }
        var bestIdx: Int?
        var bestLen = 0
        for (idx, snap) in prefixSnapshots.enumerated() {
            let len = snap.tokenIDs.count
            if let agreedTokenCount, len != agreedTokenCount { continue }
            guard len > bestLen, len <= maxRestorable else { continue }
            guard Array(fullPromptTokens.prefix(len)) == snap.tokenIDs else { continue }
            guard validateSnapshotShape(snap, includeSelfContained: snap.selfContainedSparse != nil)
            else { continue }
            let canRewindSlot =
                len <= slot.processedTokenHistory.count
                && Array(slot.processedTokenHistory.prefix(len)) == snap.tokenIDs
            let canClonePeerSlot = findCrossSlotCloneSource(for: snap, excluding: slotID) != nil
            let canSelfContained = snap.selfContainedSparse != nil
            guard canRewindSlot || canClonePeerSlot || canSelfContained else { continue }
            bestLen = len
            bestIdx = idx
        }
        if bestIdx == nil, let slots = sessionSlotsStorage {
            // Check direct peer-slot exact-cursor clone (`sourceSlot.processedTokens == len`, `V3-IDEA-66`):
            var bestPeerID: Int?
            var bestPeerLen = 0
            for peer in slots where peer.slotID != slotID {
                let len = peer.processedTokens
                if let agreedTokenCount, len != agreedTokenCount { continue }
                guard len > bestPeerLen, len >= 15, len <= maxRestorable,
                    peer.processedTokenHistory.count == len,
                    Array(fullPromptTokens.prefix(len)) == peer.processedTokenHistory
                else { continue }
                bestPeerLen = len
                bestPeerID = peer.slotID
            }
            if let srcID = bestPeerID {
                do {
                    return try clonePrefixFromSlot(
                        sourceSlot: srcID,
                        targetSlot: slotID,
                        prefixLen: bestPeerLen
                    )
                } catch {
                    resetSlotAfterFailedRestore(slot, slotID: slotID)
                    return 0
                }
            }
        }
        guard let matchIdx = bestIdx else {
            if let key = loadedKey, let kind = loadedKind {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
            }
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            resetEmpty()
            return 0
        }
        let snap = prefixSnapshots[matchIdx]
        let snapKind: TTDDCacheKind =
            (loadedPersistentIDs == snap.tokenIDs ? loadedKind : nil)
            ?? (snap.isPinned ? .prefixSnapshot : .prefixTrie)
        let useInPlaceRewind =
            snap.tokenIDs.count <= slot.processedTokenHistory.count
            && Array(slot.processedTokenHistory.prefix(snap.tokenIDs.count)) == snap.tokenIDs

        if !useInPlaceRewind, let peerSource = findCrossSlotCloneSource(for: snap, excluding: slotID) {
            // Fast `< 2 ms` unified-RAM `clonePrefixFromSlot` directly from `peerSource`'s preallocated KV & indexer rings,
            // preferring zero-SSD RAM `memcpy` even when `snap` also has a self-contained blob!
            do {
                let cloned = try clonePrefixFromSlot(
                    sourceSlot: peerSource.slotID,
                    targetSlot: slotID,
                    prefixLen: snap.tokenIDs.count
                )
                NanoPrefixCachePersistence.recordRestoreMetric(for: snap, kind: snapKind)
                NanoPrefixCachePersistence.restoreWarmExperts(for: snap, experts: experts)
                return cloned
            } catch {
                resetSlotAfterFailedRestore(slot, slotID: slotID)
                return 0
            }
        }

        do {
            var gdpCursor = 0
            var sparseCursor = 0
            for block in geometry.blocks {
                switch block.mixer {
                case .gdp:
                    let g = snap.gdpSnapshots[gdpCursor]
                    gdpCursor += 1
                    guard let q = slot.gdpQConvStates[block.block],
                        let k = slot.gdpKConvStates[block.block],
                        let v = slot.gdpVConvStates[block.block],
                        let r = slot.gdpRecurrentStates[block.block],
                        g.qConv.count * 4 == q.length, g.kConv.count * 4 == k.length,
                        g.vConv.count * 4 == v.length, g.recurrent.count * 4 == r.length
                    else {
                        if let key = loadedKey, let kind = loadedKind {
                            NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
                        }
                        NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
                        resetSlotAfterFailedRestore(slot, slotID: slotID)
                        return 0
                    }
                    g.qConv.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(q.contents(), b, q.length) } }
                    g.kConv.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(k.contents(), b, k.length) } }
                    g.vConv.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(v.contents(), b, v.length) } }
                    g.recurrent.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(r.contents(), b, r.length) } }
                case .sparseMQA:
                    let owned = snap.sparseOwnedCounts[sparseCursor]
                    let rep = snap.sparseReplicatedCounts[sparseCursor]
                    let scIdx = sparseCursor
                    sparseCursor += 1
                    if useInPlaceRewind {
                        if let kv = slot.sparseKVStores[block.block] {
                            try kv.rewind(ownedRows: owned, replicatedRows: rep)
                        }
                        if let idxS = slot.sparseIndexerKeys[block.block], idxS.count != owned {
                            try idxS.rewind(to: owned)
                        }
                    } else if let scList = snap.selfContainedSparse, scIdx < scList.count {
                        let sc = scList[scIdx]
                        if let kv = slot.sparseKVStores[block.block] {
                            try kv.restoreShortContextSnapshot(
                                ownedRows: owned,
                                replicatedRows: rep,
                                replicatedK: sc.replicatedK,
                                replicatedV: sc.replicatedV,
                                ownedK: sc.ownedK,
                                ownedV: sc.ownedV
                            )
                        }
                        if let idxS = slot.sparseIndexerKeys[block.block] {
                            try idxS.restoreFirstRows(sc.indexerKeys, rowCount: owned)
                        }
                    } else {
                        if let key = loadedKey, let kind = loadedKind {
                            NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
                        }
                        NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
                        resetSlotAfterFailedRestore(slot, slotID: slotID)
                        return 0
                    }
                }
            }
            guard snap.finalWideStreamsBF16.count * 2 == slot.wideStreamsBuf.length else {
                if let key = loadedKey, let kind = loadedKind {
                    NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
                }
                NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
                resetSlotAfterFailedRestore(slot, slotID: slotID)
                return 0
            }
            snap.finalWideStreamsBF16.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(slot.wideStreamsBuf.contents(), base, snap.finalWideStreamsBF16.count * 2)
                }
            }
            slot.processedTokens = snap.tokenIDs.count
            slot.processedTokenHistory = snap.tokenIDs
            slot.needsFreshResetIfNoRestore = false
            if slotID == 0 {
                memcpy(state.wideStreamsBuf.contents(), slot.wideStreamsBuf.contents(), slot.wideStreamsBuf.length)
                deferredFinalTail = nil
                processedTokens = slot.processedTokens
                processedTokenHistory = slot.processedTokenHistory
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
                if let mtp = mtpDraftEngine {
                    if useInPlaceRewind, let mtpCur = snap.mtpCursor,
                        mtpCur.nextPosition <= mtp.nextPosition,
                        mtpCur.nextPosition == snap.tokenIDs.count - 1
                    {
                        try mtp.rewind(to: mtpCur)
                        let hidden = Mistral5NanoModelGeometry.hiddenSize
                        if let cb = try? makeCommandBuffer(), let enc = context.makeDecodeComputeEncoder(cb) {
                            encodeWideRead(
                                encoder: enc,
                                streamsOffset: 0,
                                readHandles: trunk.topLevel.finalReadLogitAndNorm,
                                output: state.finalHiddenBuf,
                                tokens: 1,
                                eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                            )
                            enc.endEncoding()
                            try commitAndWait(cb, label: "nano.slot0.prefixMTPHidden")
                            let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                            mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
                        }
                    } else if let scMTP = snap.selfContainedMTP {
                        try mtp.restoreShortContextSnapshot(
                            cursor: scMTP.cursor,
                            replicatedK: scMTP.sparse.replicatedK,
                            replicatedV: scMTP.sparse.replicatedV,
                            ownedK: scMTP.sparse.ownedK,
                            ownedV: scMTP.sparse.ownedV,
                            indexerKeysData: scMTP.sparse.indexerKeys
                        )
                        mtpPendingEagleHiddens = scMTP.finalTargetHidden
                    } else {
                        // Snapshot was captured on `slotID 1..3` (or during multi-stream interleaved prefill
                        // where `mtpDraftEngine` is inactive): keep the valid target prefix snapshot intact
                        // and reset `mtp` cleanly so `slot 0` runs fast target decode without re-prefilling!
                        mtp.reset()
                        mtpDesyncFallbackCount &+= 1
                    }
                }
            }
        } catch {
            if let key = loadedKey, let kind = loadedKind {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
            }
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            resetSlotAfterFailedRestore(slot, slotID: slotID)
            return 0
        }
        NanoPrefixCachePersistence.recordRestoreMetric(for: snap, kind: snapKind)
        NanoPrefixCachePersistence.restoreWarmExperts(for: snap, experts: experts)
        return snap.tokenIDs.count
    }

    /// Non-throwing cache-failure recovery used by lockstep worker loops: never lets a cache I/O or
    /// validation error escape a control-message handler while peers continue.
    public func recoverSlotAfterCacheRestoreFailure(slotID: Int) {
        guard let slot = try? sessionSlot(slotID) else { return }
        resetSlotAfterFailedRestore(slot, slotID: slotID)
    }

    /// Captures a pinned self-contained prefix snapshot at the slot's current position
    /// (exact end-of-tools boundary or client prompt-cache breakpoint).
    public func captureSlotPinnedSnapshotIfAvailable(
        slotID: Int, ttlSeconds: Double? = nil
    ) {
        guard let slot = try? sessionSlot(slotID), slot.allowPrefixCache,
            isPrefixCacheEnabled, slot.processedTokenHistory.count >= 15
        else { return }
        let key = TTDDCacheKey.prefixHash(tokenIDs: slot.processedTokenHistory)
        if TTDDCacheStore.shared.contains(.prefixSnapshot, key: key) { return }
        captureSlotPrefixSnapshot(
            slot: slot, tokensOverride: slot.processedTokenHistory,
            isPinned: true, ttlSecondsOverride: ttlSeconds)
    }

    private func captureSlotPrefixSnapshot(
        slot: NanoSessionSlot,
        wideOverride: [UInt16]? = nil,
        gdpOverride: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])]? = nil,
        sparseOwnedOverride: [Int]? = nil,
        sparseRepOverride: [Int]? = nil,
        mtpCursorOverride: NanoMTPDraftEngine.CursorSnapshot? = nil,
        tokensOverride: [Int]? = nil,
        isPinned: Bool = false,
        allowExtendedSelfContained: Bool = false,
        ttlSecondsOverride: Double? = nil
    ) {
        guard slot.allowPrefixCache, isPrefixCacheEnabled else { return }
        let cache = TTDDCacheStore.shared
        let storeAvailable = cache.enabled && cache.operational
        let snapTokens = tokensOverride ?? slot.processedTokenHistory
        guard snapTokens.count >= 15 else { return }
        let wantsSelfContained = isPinned || allowExtendedSelfContained
        if wantsSelfContained && !isPinned && !storeAvailable { return }
        let selfContainedLimit = isPinned
            ? Self.maxSelfContainedPinnedTokens
            : (allowExtendedSelfContained ? Self.maxSelfContainedSnapshotTokens : min(NanoSparseKVStore.allVisibleLimit, 2_048))
        if wantsSelfContained && storeAvailable && snapTokens.count > selfContainedLimit {
            return
        }
        if !wantsSelfContained
            && prefixSnapshots.contains(where: {
                $0.tokenIDs == snapTokens && !$0.isPinned && $0.selfContainedSparse == nil
            })
        {
            return
        }
        var gdpSnaps: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])] = gdpOverride ?? []
        var sparseOwned: [Int] = sparseOwnedOverride ?? []
        var sparseRep: [Int] = sparseRepOverride ?? []
        let wantSelfContained = wantsSelfContained && snapTokens.count <= selfContainedLimit
        var scSparse: [NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot]? = wantSelfContained ? [] : nil

        if gdpOverride == nil || sparseOwnedOverride == nil || sparseRepOverride == nil || scSparse != nil {
            var sCursor = 0
            for block in geometry.blocks {
                switch block.mixer {
                case .gdp:
                    if gdpOverride == nil {
                        guard
                            let q = slot.gdpQConvStates[block.block],
                            let k = slot.gdpKConvStates[block.block],
                            let v = slot.gdpVConvStates[block.block],
                            let r = slot.gdpRecurrentStates[block.block]
                        else { return }
                        gdpSnaps.append((
                            qConv: Self.copyFloats(q, count: q.length / 4),
                            kConv: Self.copyFloats(k, count: k.length / 4),
                            vConv: Self.copyFloats(v, count: v.length / 4),
                            recurrent: Self.copyFloats(r, count: r.length / 4)
                        ))
                    }
                case .sparseMQA:
                    guard let kv = slot.sparseKVStores[block.block],
                        let idxStore = slot.sparseIndexerKeys[block.block]
                    else { return }
                    let own = sparseOwnedOverride?[sCursor] ?? kv.localCount
                    let rep = sparseRepOverride?[sCursor] ?? kv.allVisibleCount
                    if sparseOwnedOverride == nil { sparseOwned.append(own) }
                    if sparseRepOverride == nil { sparseRep.append(rep) }
                    sCursor += 1
                    if scSparse != nil {
                        if let kvSnap = kv.captureShortContextSnapshot(ownedRows: own, replicatedRows: rep),
                            let idxSnap = idxStore.captureFirstRows(own)
                        {
                            scSparse?.append(
                                NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                                    replicatedK: kvSnap.replicatedK,
                                    replicatedV: kvSnap.replicatedV,
                                    ownedK: kvSnap.ownedK,
                                    ownedV: kvSnap.ownedV,
                                    indexerKeys: idxSnap
                                ))
                        } else {
                            scSparse = nil
                        }
                    }
                }
            }
        }

        let wideCount = 3 * Mistral5NanoModelGeometry.hiddenSize
        let wideCopy: [UInt16]
        if let wideOverride {
            wideCopy = wideOverride
        } else {
            let wPtr = slot.wideStreamsBuf.contents().bindMemory(to: UInt16.self, capacity: wideCount)
            wideCopy = Array(UnsafeBufferPointer(start: wPtr, count: wideCount))
        }

        var scMTP: NanoPrefixCacheSnapshot.ShortContextMTPSnapshot?
        var resolvedMTPCursor = mtpCursorOverride
        if slot.slotID == 0, let mtp = mtpDraftEngine {
            let cur = mtpCursorOverride ?? mtp.captureCursorSnapshot()
            if cur.nextPosition == snapTokens.count - 1 {
                resolvedMTPCursor = cur
                if scSparse != nil, mtpCursorOverride == nil, let mtpSnap = mtp.captureShortContextSnapshot() {
                    let hidden = Mistral5NanoModelGeometry.hiddenSize
                    let finalHidden: [Float]
                    if mtpPendingEagleHiddens.count == hidden && mtpPendingEagleTokens.isEmpty {
                        finalHidden = mtpPendingEagleHiddens
                    } else if let cb = try? makeCommandBuffer(), let enc = context.makeDecodeComputeEncoder(cb) {
                        encodeWideRead(
                            encoder: enc,
                            streamsBuffer: slot.wideStreamsBuf,
                            streamsOffset: 0,
                            readHandles: trunk.topLevel.finalReadLogitAndNorm,
                            output: state.finalHiddenBuf,
                            tokens: 1,
                            eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                        )
                        enc.endEncoding()
                        try? commitAndWait(cb, label: "nano.slot0.captureMTPHidden")
                        let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                        finalHidden = Array(UnsafeBufferPointer(start: hPtr, count: hidden))
                    } else {
                        finalHidden = []
                    }
                    if finalHidden.count == hidden {
                        scMTP = NanoPrefixCacheSnapshot.ShortContextMTPSnapshot(
                            cursor: mtpSnap.cursor,
                            sparse: NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                                replicatedK: mtpSnap.replicatedK,
                                replicatedV: mtpSnap.replicatedV,
                                ownedK: mtpSnap.ownedK,
                                ownedV: mtpSnap.ownedV,
                                indexerKeys: mtpSnap.indexerKeys
                            ),
                            finalTargetHidden: finalHidden
                        )
                    }
                }
            }
        }

        let resolvedTTL = isPinned ? Self.pinnedSnapshotTTL : (ttlSecondsOverride ?? 7 * 24 * 3600)
        let snap = NanoPrefixCacheSnapshot(
            tokenIDs: snapTokens,
            createdAt: Date(),
            ttlSeconds: resolvedTTL,
            isPinned: isPinned,
            finalWideStreamsBF16: wideCopy,
            gdpSnapshots: gdpSnaps,
            sparseOwnedCounts: sparseOwned,
            sparseReplicatedCounts: sparseRep,
            mtpCursor: resolvedMTPCursor,
            selfContainedSparse: scSparse,
            selfContainedMTP: scMTP
        )
        insertPrefixSnapshot(snap)
    }

    /// Advances one interleaved non-LRU-polluting prefill chunk (`tokens.count in 1..maxChunkTokens`, typically `64`)
    /// on `slotID` (`Milestone M4.2`), protecting active decode slots' hot L1 experts via `reservePrefillTailIDs`
    /// and automatically capturing the immortal `2,048`-token pinned system-prefix snapshot across slots!
    public func prefillSlotChunk(
        slotID: Int,
        tokens: [Int],
        isFirstChunk: Bool,
        captureSnapshotBeforeLastToken: Bool = false,
        promoteToDecodeLRU: Bool = false,
        mediaRows: [Float]? = nil,
        mediaStartIndex: Int = 0,
        hasMedia: Bool? = nil
    ) throws {
        if isFirstChunk {
            v2TraceRecorder?.pollControlIfNeeded(force: true)
        }
        let mediaActive = hasMedia ?? (mediaRows != nil)
        let N = tokens.count
        if N > state.maxChunkTokens {
            try prefillSlotSuperChunk(
                slotID: slotID,
                tokens: tokens,
                isFirstChunk: isFirstChunk,
                promoteToDecodeLRU: promoteToDecodeLRU,
                mediaRows: mediaRows,
                mediaStartIndex: mediaStartIndex,
                hasMedia: mediaActive
            )
            return
        }
        guard N >= 1, N <= state.maxChunkTokens else {
            throw Mistral5NanoMetalError.invalidBuffer("prefillSlotChunk expects 1..\(state.maxChunkTokens) tokens, got \(N)")
        }
        let slot = try sessionSlot(slotID)
        if slotID == 0 {
            try flushDeferredFinalTailIfNeeded()
            mtpDraftEngine?.recordActiveCandidateTokens(tokens)
        }
        if isFirstChunk && (slot.needsFreshResetIfNoRestore || slot.processedTokens == 0) {
            slot.needsFreshResetIfNoRestore = false
            try slot.resetAndTrimStates()
            if slotID == 0 {
                processedTokens = 0
                processedTokenHistory.removeAll(keepingCapacity: true)
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
                mtpDraftEngine?.reset()
            }
        }
        guard slot.processedTokens + N <= state.contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "slot \(slotID) prefill (\(slot.processedTokens + N)) exceeds context limit (\(state.contextLimit))")
        }

        if N == 1 && !mediaActive {
            if slotID == 0 {
                if captureSnapshotBeforeLastToken && slot.processedTokens >= 15 {
                    captureSlotPrefixSnapshot(slot: slot)
                }
                deferredFinalTail = nil
                processedTokens = slot.processedTokens
                processedTokenHistory = slot.processedTokenHistory
                try advanceSingleToken(token: tokens[0])
                try flushDeferredFinalTailIfNeeded()
                memcpy(slot.wideStreamsBuf.contents(), state.wideStreamsBuf.contents(), 3 * Mistral5NanoModelGeometry.hiddenSize * 2)
                slot.processedTokens = processedTokens
                slot.processedTokenHistory = processedTokenHistory
                if let mtp = mtpDraftEngine,
                    mtp.nextPosition == processedTokens - 1,
                    mtpPendingEagleTokens.isEmpty,
                    mtpPendingEagleHiddens.isEmpty
                {
                    let hidden = Mistral5NanoModelGeometry.hiddenSize
                    let primeCB = try makeCommandBuffer()
                    if let pEnc = context.makeDecodeComputeEncoder(primeCB) {
                        encodeWideRead(
                            encoder: pEnc,
                            streamsOffset: 0,
                            readHandles: trunk.topLevel.finalReadLogitAndNorm,
                            output: state.finalHiddenBuf,
                            tokens: 1,
                            eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                        )
                        pEnc.endEncoding()
                        try commitAndWait(primeCB, label: "nano.slot0.prefillPrimeMTPTail")
                        let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                        mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
                    }
                }
                captureSlotMilestonesIfNeeded(slot: slot)
                return
            }
        }
        if captureSnapshotBeforeLastToken && N == 1 && slot.processedTokens >= 15 {
            captureSlotPrefixSnapshot(slot: slot)
        }

        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let startPosition = slot.processedTokens
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        let snapCount: Int? = (captureSnapshotBeforeLastToken && N > 1) ? (N - 1) : nil
        var capturedGDP: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])] = []
        var capturedOwned: [Int] = []
        var capturedRep: [Int] = []

        // 1. Vocab-parallel embedding lookup + 1 batched ring all-reduce:
        //    Notice: Only initialize `wideInit` on `isFirstChunk && startPosition == 0`? Wait — EVERY new token `t`
        //    at position `startPosition + t` enters Block 0 with its OWN fresh embedding `wideInit(emb(tokens[t]))`!
        //    (In a transformer, tokens do NOT inherit previous tokens' residual stream — cross-token coupling happens
        //    exclusively through GDP conv/recurrent state and Sparse KV/indexer stores!)
        let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
        var mediaIndex = mediaStartIndex
        for i in 0..<N {
            let dst = embPtr.advanced(by: i * hidden)
            if Mistral5NanoVisionEncoder.isImagePlaceholderToken(tokens[i]) {
                if rank == 0 {
                    guard let mediaRows else {
                        throw Mistral5NanoMetalError.invalidBuffer("missing mediaRows for image token on rank 0")
                    }
                    let start = mediaIndex * hidden
                    guard start >= 0, start + hidden <= mediaRows.count else {
                        throw Mistral5NanoMetalError.invalidBuffer("media embedding index \(mediaIndex) out of range")
                    }
                    mediaRows.withUnsafeBufferPointer { src in
                        if let base = src.baseAddress {
                            dst.update(from: base.advanced(by: start), count: hidden)
                        }
                    }
                } else {
                    memset(dst, 0, hidden * MemoryLayout<Float>.stride)
                }
                mediaIndex += 1
            } else {
                try embeddings.writeLocalEmbedding(token: tokens[i], into: dst)
            }
        }
        try allReduceInPlace(buffer: state.embeddingBatchBuf, count: N * hidden, layer: 0xFF, phase: .attention)

        let initCB = try makeCommandBuffer()
        try encodeWideInit(tokens: N, into: initCB)
        try commitAndWait(initCB, label: "nano.slot\(slotID).prefill.wideInit")

        // 2. Block-major execution across all `N` tokens against `slot`'s GDP/KV/indexer states:
        for index in geometry.blocks.indices {
            let block = geometry.blocks[index]
            let handles = trunk.blocks[index]

            let readCB = try makeCommandBuffer()
            guard let rEnc = context.makeDecodeComputeEncoder(readCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill wideRead encoder")
            }
            encodeWideRead(
                encoder: rEnc,
                streamsOffset: 0,
                readHandles: handles.attentionWide.read,
                output: state.mixerNormedBuf,
                tokens: N,
                eps: eps
            )
            if let shortW = handles.shortcutWide {
                encodeWideRead(
                    encoder: rEnc,
                    streamsOffset: 0,
                    readHandles: shortW,
                    output: state.shortcutNormedBuf,
                    tokens: N,
                    eps: eps
                )
            }
            rEnc.endEncoding()
            if case .moe(let moeH) = handles.ffn {
                if moeH.shardedDownRows > 0 {
                    try encodeNanoBF16GEMM(
                        commandBuffer: readCB,
                        weightsOffset: moeH.downOffset,
                        x: state.shortcutNormedBuf,
                        y: state.moeDownShardBuf,
                        rows: moeH.shardedDownRows,
                        cols: hidden,
                        tokenCount: N
                    )
                    try encodeNanoBF16GEMM(
                        commandBuffer: readCB,
                        weightsOffset: moeH.gateOffset,
                        x: state.shortcutNormedBuf,
                        y: state.moeSharedOutBuf,
                        rows: Mistral5NanoModelGeometry.routedExperts,
                        cols: hidden,
                        tokenCount: N
                    )
                } else {
                    try encodeNanoBF16GEMM(
                        commandBuffer: readCB,
                        weightsOffset: moeH.fusedDownGate.offset,
                        x: state.shortcutNormedBuf,
                        y: state.moeDownGateBuf,
                        rows: 1_280,
                        cols: hidden,
                        tokenCount: N
                    )
                }
            }
            try commitAndWait(readCB, label: "nano.slot\(slotID).prefill.read.\(block.block)")

            var routings: [Mistral5NanoRouterResult] = []
            var moeOffsets: [Int: UInt64] = [:]
            var moeHandle: NVMeAsyncReadHandle?
            if case .moe(let moeH) = handles.ffn {
                let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                if moeH.shardedDownRows > 0 {
                    let gateSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: N * 512)
                    for t in 0..<N {
                        memcpy(downGateBase.advanced(by: t * 1_280 + 768), gateSrc.advanced(by: t * 512), 512 * 4)
                    }
                }
                routings.reserveCapacity(N)
                var freqByExpert = [Int](repeating: 0, count: 512)
                for t in 0..<N {
                    let r = try Mistral5NanoRouterCPU.routeFromPointer(
                        logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                        biases: moeH.routerBiasesCPU,
                        topKLimit: qualityProfile.prefillActiveExperts,
                        cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                    )
                    routings.append(r)
                    for eid in r.expertIDs {
                        freqByExpert[eid] += 1
                    }
                }
                if let traceRec = v2TraceRecorder {
                    traceRec.recordBatch(
                        blockIndex: block.block,
                        routings: routings,
                        shortcutFloat32Ptr: UnsafePointer(
                            state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                        ),
                        tokenCount: N
                    )
                }
                if promoteToDecodeLRU, let lastRouting = routings.last {
                    experts.seedLastRouted(block: block.block, expertIDs: lastRouting.expertIDs)
                }
                let uniqueSorted = Mistral5NanoRouterCPU.unionSorted512(routings)
                let shieldedIDs: [Int]?
                if promoteToDecodeLRU {
                    let totalMoEBlocks = 28 + (experts.mtpCache == nil && mtpDraftEngine != nil ? 1 : 0)
                    let perBlockShieldCap = max(16, min(96, (experts.l1Capacity - 64) / max(1, totalMoEBlocks)))
                    let rankedByFreq = uniqueSorted.sorted {
                        if freqByExpert[$0] != freqByExpert[$1] { return freqByExpert[$0] > freqByExpert[$1] }
                        return $0 < $1
                    }
                    shieldedIDs = Array(rankedByFreq.prefix(perBlockShieldCap))
                } else {
                    shieldedIDs = nil
                }
                // Non-LRU-polluting prefill admission (`promoteToDecodeLRU: false` when concurrent slots are decoding;
                // balanced shielded admission when solo prefill warms `L1` for decode without evicting earlier blocks!).
                let prepared = try experts.beginPrefillUnionLoad(
                    block: block.block,
                    uniqueSortedExperts: uniqueSorted,
                    promoteToDecodeLRU: promoteToDecodeLRU,
                    shieldedExpertIDs: shieldedIDs
                )
                moeOffsets = prepared.offsets
                moeHandle = prepared.handle

                if let amxSpecRouter,
                    let nextIdx = nextMoEBlockIndex[index],
                    case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                    let nextShortW = trunk.blocks[nextIdx].shortcutWide
                {
                    amxSpecRouter.submitPrefillCrossBlockLookahead(
                        wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                        tokenCount: N,
                        nextProbe: NanoAMXSpeculativeRouter.ProbeSpec(
                            targetBlockNumber: geometry.blocks[nextIdx].block,
                            readLogitOffset: nextShortW.readLogit.offset,
                            normWeightOffset: nextShortW.normWeight.offset,
                            gateWeightOffset: nextMoEH.gateOffset,
                            biases: nextMoEH.routerBiasesCPU,
                            scanCount: 16,
                            maxPrefetch: 16,
                            maxInFlightCap: 16
                        )
                    )
                }
            }

            do {
                switch handles.attention {
                case .gdp(let gdpH):
                    let gdpSnap = try executeSlotPrefillGDP(
                        slot: slot,
                        blockIndex: block.block,
                        handles: gdpH,
                        tokens: N,
                        snapshotAfterTokens: snapCount
                    )
                    if let gdpSnap { capturedGDP.append(gdpSnap) }
                case .sparse(let sparseH):
                    if let sc = snapCount,
                        let kv = slot.sparseKVStores[block.block]
                    {
                        var ownAtSnap = kv.localCount
                        var repAtSnap = kv.allVisibleCount
                        for t in 0..<sc {
                            let pos = startPosition + t
                            if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) { ownAtSnap += 1 }
                            if pos < NanoSparseKVStore.allVisibleLimit && repAtSnap == pos { repAtSnap += 1 }
                        }
                        capturedOwned.append(ownAtSnap)
                        capturedRep.append(repAtSnap)
                    }
                    try executeSlotPrefillSparse(
                        slot: slot,
                        blockIndex: block.block,
                        handles: sparseH,
                        startPosition: startPosition,
                        tokens: N
                    )
                }

                if case .moe(let moeH) = handles.ffn,
                    moeH.shardedDownRows > 0,
                    let ringColl = collectives as? Mistral5NanoRingCollectives
                {
                    let shardRows = moeH.shardedDownRows
                    let chunkFloats = N * shardRows
                    let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                    if N * hidden * 2 + chunkFloats * 4 <= 8_800 {
                        let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                        let shardPtr = UnsafePointer(
                            state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                        if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                            state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                        }
                        try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                            guard let gBase = gBuf.baseAddress else { return }
                            try ringColl.allReduceAndGatherInPlace(
                                reducePointer: reducePtr,
                                reduceCount: N * hidden,
                                localShardPointer: shardPtr,
                                shardCount: chunkFloats,
                                gatheredOutPointer: gBase,
                                layer: block.block,
                                phase: .attention
                            )
                            for r in 0..<worldSize {
                                let rSrc = gBase.advanced(by: r * chunkFloats)
                                for t in 0..<N {
                                    memcpy(
                                        downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                        rSrc.advanced(by: t * shardRows),
                                        shardRows * 4
                                    )
                                }
                            }
                        }
                    } else {
                        try allReduceInPlace(
                            buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                        if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                            state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                        }
                        try state.moeDownGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                            guard let rBase = recvRaw.baseAddress else { return }
                            try ringColl.allGatherRaw(
                                local: state.moeDownShardBuf.contents(),
                                output: rBase,
                                chunkBytes: chunkFloats * 4,
                                layer: UInt8(clamping: block.block)
                            )
                        }
                        state.moeDownGatherHostBuf.withUnsafeBufferPointer { gPtr in
                            guard let gBase = gPtr.baseAddress else { return }
                            for r in 0..<worldSize {
                                let rSrc = gBase.advanced(by: r * chunkFloats)
                                for t in 0..<N {
                                    memcpy(
                                        downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                        rSrc.advanced(by: t * shardRows),
                                        shardRows * 4
                                    )
                                }
                            }
                        }
                    }
                } else {
                    try allReduceInPlace(
                        buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                }
            } catch {
                _ = try? moeHandle?.wait()
                throw error
            }

            guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
                let wCB = try makeCommandBuffer()
                guard let wEnc = context.makeDecodeComputeEncoder(wCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill no-FFN write encoder")
                }
                encodeWideWrite(
                    encoder: wEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: handles.attentionWide,
                    tokens: N,
                    maxForget: maxForget
                )
                wEnc.endEncoding()
                try commitAndWait(wCB, label: "nano.slot\(slotID).prefill.noFFN.\(block.block)")
                continue
            }

            switch ffnHandles {
            case .dense(let denseH):
                let dCB = try makeCommandBuffer()
                guard let wEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill dense encoder")
                }
                encodeWideWrite(
                    encoder: wEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: handles.attentionWide,
                    tokens: N,
                    maxForget: maxForget
                )
                encodeWideRead(
                    encoder: wEnc,
                    streamsOffset: 0,
                    readHandles: ffnWide.read,
                    output: state.ffnNormedBuf,
                    tokens: N,
                    eps: eps
                )
                wEnc.endEncoding()
                try encodeNanoBF16GEMM(
                    commandBuffer: dCB,
                    weightsOffset: denseH.w1.offset,
                    x: state.ffnNormedBuf,
                    y: state.ffnMidBuf,
                    rows: denseH.localIntermediateSize,
                    cols: hidden,
                    tokenCount: N
                )
                guard let aEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill dense act encoder")
                }
                encodeClampedReLU2(
                    encoder: aEnc,
                    input: state.ffnMidBuf,
                    output: state.ffnActBuf,
                    count: N * denseH.localIntermediateSize
                )
                aEnc.endEncoding()
                try encodeNanoBF16GEMM(
                    commandBuffer: dCB,
                    weightsOffset: denseH.w2.offset,
                    x: state.ffnActBuf,
                    y: state.blockUpdateBuf,
                    rows: hidden,
                    cols: denseH.localIntermediateSize,
                    tokenCount: N
                )
                try commitAndWait(dCB, label: "nano.slot\(slotID).prefill.dense.\(block.block)")

                try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .ffn)

                let postCB = try makeCommandBuffer()
                guard let pEnc = context.makeDecodeComputeEncoder(postCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill post-dense encoder")
                }
                encodeWideWrite(
                    encoder: pEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: ffnWide,
                    tokens: N,
                    maxForget: maxForget
                )
                pEnc.endEncoding()
                try commitAndWait(postCB, label: "nano.slot\(slotID).prefill.denseWrite.\(block.block)")

            case .moe(let moeH):
                try executePrefillMoE(
                    blockIndex: block.block,
                    attnWide: handles.attentionWide,
                    ffnWide: ffnWide,
                    handles: moeH,
                    tokens: N,
                    tokenRoutings: routings,
                    slabOffsets: moeOffsets,
                    nvmeHandle: moeHandle,
                    eps: eps,
                    maxForget: maxForget
                )
            }
        }

        let wideCount = 3 * hidden
        let wideBytes = wideCount * 2
        var pendingSlotWideCopy: [UInt16]?
        if let sc = snapCount, sc >= 1, startPosition + sc >= 15 {
            let wBase = state.wideStreamsBuf.contents().advanced(by: (sc - 1) * wideBytes)
                .bindMemory(to: UInt16.self, capacity: wideCount)
            pendingSlotWideCopy = Array(UnsafeBufferPointer(start: wBase, count: wideCount))
        }

        // Advance `mtpDraftEngine` on Slot `0` when solo (`promoteToDecodeLRU`) and MTP is synchronized (`mtp.nextPosition == max(0, startPosition - 1)`):
        var inPlaceSlotMTPCursor: NanoMTPDraftEngine.CursorSnapshot?
        if slotID == 0,
            !mediaActive,
            let mtp = mtpDraftEngine,
            (startPosition == 0 && mtp.nextPosition == 0)
                || (startPosition > 0
                    && mtp.nextPosition == startPosition - 1
                    && mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden)
        {
            let finalReadCB = try makeCommandBuffer()
            guard let fEnc = context.makeDecodeComputeEncoder(finalReadCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot0 MTP prefill readout encoder")
            }
            encodeWideRead(
                encoder: fEnc,
                streamsOffset: 0,
                readHandles: trunk.topLevel.finalReadLogitAndNorm,
                output: state.mixerNormedBuf,
                tokens: N,
                eps: eps
            )
            fEnc.endEncoding()
            try commitAndWait(finalReadCB, label: "nano.slot0.mtpPrefillHiddens")

            let hiddensPtr = state.mixerNormedBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            if mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden {
                mtpPendingEagleTokens.append(tokens[0])
            }
            let holdLastPairForSnap = (snapCount == N - 1) && (N >= 2)
            let preSnapUpper = holdLastPairForSnap ? (N - 2) : (N - 1)
            for t in 0..<preSnapUpper {
                mtpPendingEagleTokens.append(tokens[t + 1])
                mtpPendingEagleHiddens.append(
                    contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: t * hidden), count: hidden)
                )
            }
            if !mtpPendingEagleTokens.isEmpty
                && mtpPendingEagleHiddens.count >= mtpPendingEagleTokens.count * hidden
            {
                let drainCount = mtpPendingEagleTokens.count
                try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf in
                    guard let hBase = hBuf.baseAddress else { return }
                    try mtp.prefillEagleBatch(tokens: mtpPendingEagleTokens, targetHiddensPtr: hBase)
                }
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeFirst(drainCount * hidden)
            }
            if holdLastPairForSnap {
                inPlaceSlotMTPCursor = mtp.captureCursorSnapshot()
                let tLast = N - 2
                try mtp.prefillEagleBatch(
                    tokens: [tokens[tLast + 1]],
                    targetHiddensPtr: hiddensPtr.advanced(by: tLast * hidden)
                )
            }
            mtpPendingEagleHiddens.append(
                contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: (N - 1) * hidden), count: hidden)
            )
        } else if slotID == 0 {
            if mtpDraftEngine != nil && !mediaActive {
                mtpDesyncFallbackCount &+= 1
            }
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
        }

        if let sc = snapCount, let wCopy = pendingSlotWideCopy {
            var snapToks = slot.processedTokenHistory
            snapToks.append(contentsOf: tokens.prefix(sc))
            let persistExtended = TTDDCacheStore.shared.enabled && TTDDCacheStore.shared.operational
            // Always capture a bounded (`~7.56 MiB`) metadata-only snapshot in `prefixSnapshots` as well when
            // `snapToks.count > 2,048` so `clonePrefixFromSlot` (`V3-IDEA-66`) can clone ordinary `>2K..16K`
            // shared prefixes directly from this slot's live unified-RAM KV/indexer rings in `< 2 ms` (`0` SSD I/O)!
            if persistExtended && snapToks.count > 2_048 {
                captureSlotPrefixSnapshot(
                    slot: slot,
                    wideOverride: wCopy,
                    gdpOverride: capturedGDP,
                    sparseOwnedOverride: capturedOwned,
                    sparseRepOverride: capturedRep,
                    mtpCursorOverride: (sc == N - 1) ? inPlaceSlotMTPCursor : nil,
                    tokensOverride: snapToks,
                    allowExtendedSelfContained: false
                )
            }
            captureSlotPrefixSnapshot(
                slot: slot,
                wideOverride: wCopy,
                gdpOverride: capturedGDP,
                sparseOwnedOverride: capturedOwned,
                sparseRepOverride: capturedRep,
                mtpCursorOverride: (sc == N - 1) ? inPlaceSlotMTPCursor : nil,
                tokensOverride: snapToks,
                allowExtendedSelfContained: persistExtended
            )
        }

        // Persist the final token `(N - 1)`'s wide residual into `slot.wideStreamsBuf`:
        memcpy(
            slot.wideStreamsBuf.contents(),
            state.wideStreamsBuf.contents().advanced(by: (N - 1) * wideBytes),
            wideBytes
        )
        slot.processedTokens += N
        slot.processedTokenHistory.append(contentsOf: tokens)
        if slotID == 0 {
            if N > 1 {
                memcpy(state.wideStreamsBuf.contents(), slot.wideStreamsBuf.contents(), wideBytes)
            }
            deferredFinalTail = nil
            processedTokens = slot.processedTokens
            processedTokenHistory = slot.processedTokenHistory
        }

        // Capture immortal cross-slot pinned system-prefix snapshot(s) at every configured milestone
        // (`2,048` universal Three-Role prompt + `8,576` extended OpenCode system+tools prefix)!
        captureSlotMilestonesIfNeeded(slot: slot)
    }

    /// Shared deterministic milestone/block-checkpoint capture called on every prefill exit
    /// (including the `N == 1` slot-0 fast path). Only stops for milestones within the
    /// self-contained capture limit so no prefill split is spent on an uncapturable snapshot.
    private func captureSlotMilestonesIfNeeded(slot: NanoSessionSlot) {
        guard slot.allowPrefixCache, isPrefixCacheEnabled else { return }
        let limit = Self.maxSelfContainedSnapshotTokens
        for milestone in Self.pinnedPrefixMilestones
        where slot.processedTokens == milestone && milestone <= limit {
            captureSlotPrefixSnapshot(slot: slot, isPinned: true)
        }
        if NanoPrefixCachePersistence.isBlockCheckpointTokenCount(slot.processedTokens),
            slot.processedTokens <= limit
        {
            // Keep a bounded metadata-only block checkpoint (`~7.56 MiB`, capped by `maxPrefixSnapshots = 4`)
            // in `prefixSnapshots` for `> 2,048` ordinary prefixes so `clonePrefixFromSlot` (`V3-IDEA-66`)
            // works in `< 2 ms` from unified RAM even when `TTDDCacheStore` is disabled or on SSD!
            if slot.processedTokens > 2_048 {
                captureSlotPrefixSnapshot(slot: slot, allowExtendedSelfContained: false)
            }
            if TTDDCacheStore.shared.enabled, TTDDCacheStore.shared.operational {
                captureSlotPrefixSnapshot(slot: slot, allowExtendedSelfContained: true)
            }
        }
    }

    /// Block-major super-chunk prefill (`M <= 2,048` tokens) on any `NanoSessionSlot[0..3]` when `0` concurrent
    /// decode sessions are active: loads each MoE block's `<= 512` unique experts from NVMe **once** across all
    /// `32` `64`-token sub-chunks (`6.5x` fewer cold NVMe reads -> `47 tok/s` cold prefill instead of `29 tok/s`!).
    private func prefillSlotSuperChunk(
        slotID: Int,
        tokens: [Int],
        isFirstChunk: Bool,
        promoteToDecodeLRU: Bool,
        mediaRows: [Float]?,
        mediaStartIndex: Int,
        hasMedia: Bool
    ) throws {
        let M = tokens.count
        let B = state.maxChunkTokens
        guard M > B, M <= NanoSessionState.superPrefillTokens else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefillSlotSuperChunk expects \(B + 1)..\(NanoSessionState.superPrefillTokens) tokens, got \(M)")
        }
        let slot = try sessionSlot(slotID)
        if slotID == 0 {
            try flushDeferredFinalTailIfNeeded()
            mtpDraftEngine?.recordActiveCandidateTokens(tokens)
        }
        if isFirstChunk && (slot.needsFreshResetIfNoRestore || slot.processedTokens == 0) {
            slot.needsFreshResetIfNoRestore = false
            try slot.resetAndTrimStates()
            if slotID == 0 {
                processedTokens = 0
                processedTokenHistory.removeAll(keepingCapacity: true)
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
                mtpDraftEngine?.reset()
            }
        }
        guard slot.processedTokens + M <= state.contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "slot \(slotID) super-prefill (\(slot.processedTokens + M)) exceeds context limit (\(state.contextLimit))")
        }

        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let basePosition = slot.processedTokens
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        let wideBytesPerToken = 3 * hidden * 2

        // 1. Initialize `state.superWideStreamsBuf[0..<M]` in `B`-token sub-chunks:
        var mediaIndex = mediaStartIndex
        var initOffset = 0
        while initOffset < M {
            let N = min(B, M - initOffset)
            let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            for i in 0..<N {
                let tok = tokens[initOffset + i]
                let dst = embPtr.advanced(by: i * hidden)
                if Mistral5NanoVisionEncoder.isImagePlaceholderToken(tok) {
                    if rank == 0 {
                        guard let mediaRows else {
                            throw Mistral5NanoMetalError.invalidBuffer("missing mediaRows for image token on rank 0")
                        }
                        let start = mediaIndex * hidden
                        guard start >= 0, start + hidden <= mediaRows.count else {
                            throw Mistral5NanoMetalError.invalidBuffer("media embedding index \(mediaIndex) out of range")
                        }
                        mediaRows.withUnsafeBufferPointer { src in
                            if let base = src.baseAddress {
                                dst.update(from: base.advanced(by: start), count: hidden)
                            }
                        }
                    } else {
                        memset(dst, 0, hidden * MemoryLayout<Float>.stride)
                    }
                    mediaIndex += 1
                } else {
                    try embeddings.writeLocalEmbedding(token: tok, into: dst)
                }
            }
            try allReduceInPlace(buffer: state.embeddingBatchBuf, count: N * hidden, layer: 0xFF, phase: .attention)

            let initCB = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(initCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill wideInit encoder")
            }
            var tokU = UInt32(N)
            let total = N * hidden
            enc.setComputePipelineState(pipelines.wideInitFromF32PSO)
            enc.setBuffer(state.embeddingBatchBuf, offset: 0, index: 0)
            enc.setBuffer(state.superWideStreamsBuf, offset: initOffset * wideBytesPerToken, index: 1)
            enc.setBytes(&tokU, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (total + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            enc.endEncoding()
            try commitAndWait(initCB, label: "nano.slot\(slotID).superWideInit")
            initOffset += N
        }

        // 2. Block-major execution across all `M` tokens against `slot`'s GDP/KV/indexer states:
        for index in geometry.blocks.indices {
            let block = geometry.blocks[index]
            let handles = trunk.blocks[index]

            var blockRoutings: [Mistral5NanoRouterResult] = []
            var blockMoEOffsets: [Int: UInt64] = [:]
            var pendingBlockNVMeHandle: NVMeAsyncReadHandle?
            if case .moe(let moeH) = handles.ffn, let shortW = handles.shortcutWide {
                let gateCB = try makeCommandBuffer()
                var gOff = 0
                while gOff < M {
                    let N = min(B, M - gOff)
                    guard let gEnc = context.makeDecodeComputeEncoder(gateCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill gate encoder")
                    }
                    encodeWideRead(
                        encoder: gEnc,
                        streamsBuffer: state.superWideStreamsBuf,
                        streamsOffset: gOff * wideBytesPerToken,
                        readHandles: shortW,
                        output: state.shortcutNormedBuf,
                        tokens: N,
                        eps: eps
                    )
                    var rows512: UInt32 = 512
                    var cols3072 = UInt32(hidden)
                    if N > 8 {
                        var tokU = UInt32(N)
                        gEnc.setComputePipelineState(pipelines.gemmBF16B16PSO)
                        gEnc.setBuffer(trunk.buffer, offset: moeH.gateOffset, index: 0)
                        gEnc.setBuffer(state.shortcutNormedBuf, offset: 0, index: 1)
                        gEnc.setBuffer(state.superGateLogitsBuf, offset: gOff * 512 * 4, index: 2)
                        gEnc.setBytes(&rows512, length: 4, index: 3)
                        gEnc.setBytes(&cols3072, length: 4, index: 4)
                        gEnc.setBytes(&tokU, length: 4, index: 5)
                        gEnc.dispatchThreadgroups(
                            MTLSize(width: 512 / 4, height: (N + 15) / 16, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                    } else {
                        var localT = 0
                        while localT < N {
                            let subV = min(4, N - localT)
                            var tokV = UInt32(subV)
                            gEnc.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
                            gEnc.setBuffer(trunk.buffer, offset: moeH.gateOffset, index: 0)
                            gEnc.setBuffer(state.shortcutNormedBuf, offset: localT * hidden * 4, index: 1)
                            gEnc.setBuffer(state.superGateLogitsBuf, offset: (gOff + localT) * 512 * 4, index: 2)
                            gEnc.setBytes(&rows512, length: 4, index: 3)
                            gEnc.setBytes(&cols3072, length: 4, index: 4)
                            gEnc.setBytes(&tokV, length: 4, index: 5)
                            gEnc.dispatchThreadgroups(
                                MTLSize(width: 512 / 16, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                            )
                            localT += subV
                        }
                    }
                    gEnc.endEncoding()
                    gOff += N
                }
                try commitAndWait(gateCB, label: "nano.slot\(slotID).superGate.\(block.block)")

                let allGatesBase = state.superGateLogitsBuf.contents().bindMemory(to: Float.self, capacity: M * 512)
                blockRoutings.reserveCapacity(M)
                var freqByExpert = [Int](repeating: 0, count: 512)
                var weightByExpert = [Float](repeating: 0, count: 512)
                var uniqueSet = Set<Int>()
                uniqueSet.reserveCapacity(min(512, M * 10))
                for t in 0..<M {
                    let r = try Mistral5NanoRouterCPU.routeFromPointer(
                        logitsPtr: allGatesBase.advanced(by: t * 512),
                        biases: moeH.routerBiasesCPU,
                        topKLimit: qualityProfile.prefillActiveExperts,
                        cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                    )
                    blockRoutings.append(r)
                    for (slotIdx, eid) in r.expertIDs.enumerated() {
                        uniqueSet.insert(eid)
                        freqByExpert[eid] += 1
                        weightByExpert[eid] += r.weights[slotIdx]
                    }
                }
                blockRoutings = Self.pruneSuperPrefillBlockExpertsIfNeeded(
                    routings: blockRoutings,
                    uniqueSet: &uniqueSet,
                    freqByExpert: &freqByExpert,
                    weightByExpert: weightByExpert,
                    maxUniqueExperts: qualityProfile.prefillMaxUniqueExpertsPerBlock
                )
                if let traceRec = v2TraceRecorder {
                    let tailN = ((M - 1) % B) + 1
                    traceRec.recordBatch(
                        blockIndex: block.block,
                        routings: blockRoutings,
                        shortcutFloat32Ptr: nil,
                        tokenCount: M
                    )
                    traceRec.recordShortcutSamplesOnly(
                        blockIndex: block.block,
                        shortcutFloat32Ptr: UnsafePointer(
                            state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: tailN * hidden)
                        ),
                        tokenCount: tailN
                    )
                }
                if promoteToDecodeLRU, let lastRouting = blockRoutings.last {
                    experts.seedLastRouted(block: block.block, expertIDs: lastRouting.expertIDs)
                }
                let uniqueSorted = uniqueSet.sorted()
                let shieldedIDs: [Int]?
                if promoteToDecodeLRU {
                    let totalMoEBlocks = 28 + (mtpDraftEngine != nil ? 1 : 0)
                    let perBlockShieldCap = max(16, min(96, (experts.l1Capacity - 128) / max(1, totalMoEBlocks)))
                    let rankedByFreq = uniqueSorted.sorted {
                        if freqByExpert[$0] != freqByExpert[$1] { return freqByExpert[$0] > freqByExpert[$1] }
                        return $0 < $1
                    }
                    shieldedIDs = Array(rankedByFreq.prefix(perBlockShieldCap))
                } else {
                    shieldedIDs = nil
                }
                let prepared = try experts.beginPrefillUnionLoad(
                    block: block.block,
                    uniqueSortedExperts: uniqueSorted,
                    promoteToDecodeLRU: promoteToDecodeLRU,
                    shieldedExpertIDs: shieldedIDs
                )
                blockMoEOffsets = prepared.offsets
                pendingBlockNVMeHandle = prepared.handle
            }

            do {
                var subStart = 0
                while subStart < M {
                    let N = min(B, M - subStart)
                    let streamsByteOffset = subStart * wideBytesPerToken
                    let subGlobalStart = basePosition + subStart

                    let readCB = try makeCommandBuffer()
                    guard let rEnc = context.makeDecodeComputeEncoder(readCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill read encoder")
                    }
                    encodeWideRead(
                        encoder: rEnc,
                        streamsBuffer: state.superWideStreamsBuf,
                        streamsOffset: streamsByteOffset,
                        readHandles: handles.attentionWide.read,
                        output: state.mixerNormedBuf,
                        tokens: N,
                        eps: eps
                    )
                    if let shortW = handles.shortcutWide {
                        encodeWideRead(
                            encoder: rEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            readHandles: shortW,
                            output: state.shortcutNormedBuf,
                            tokens: N,
                            eps: eps
                        )
                    }
                    rEnc.endEncoding()
                    if case .moe(let moeH) = handles.ffn {
                        if moeH.shardedDownRows > 0 {
                            try encodeNanoBF16GEMM(
                                commandBuffer: readCB,
                                weightsOffset: moeH.downOffset,
                                x: state.shortcutNormedBuf,
                                y: state.moeDownShardBuf,
                                rows: moeH.shardedDownRows,
                                cols: hidden,
                                tokenCount: N
                            )
                        } else {
                            try encodeNanoBF16GEMM(
                                commandBuffer: readCB,
                                weightsOffset: moeH.fusedDownGate.offset,
                                x: state.shortcutNormedBuf,
                                y: state.moeDownGateBuf,
                                rows: 1_280,
                                cols: hidden,
                                tokenCount: N
                            )
                        }
                    }
                    try commitAndWait(readCB, label: "nano.slot\(slotID).superRead.\(block.block)")

                    let subRoutings = blockRoutings.isEmpty
                        ? [] : Array(blockRoutings[subStart..<(subStart + N)])

                    switch handles.attention {
                    case .gdp(let gdpH):
                        _ = try executeSlotPrefillGDP(
                            slot: slot,
                            blockIndex: block.block,
                            handles: gdpH,
                            tokens: N,
                            snapshotAfterTokens: nil
                        )
                    case .sparse(let sparseH):
                        try executeSlotPrefillSparse(
                            slot: slot,
                            blockIndex: block.block,
                            handles: sparseH,
                            startPosition: subGlobalStart,
                            tokens: N
                        )
                    }

                    if case .moe(let moeH) = handles.ffn,
                        moeH.shardedDownRows > 0,
                        let ringColl = collectives as? Mistral5NanoRingCollectives
                    {
                        let shardRows = moeH.shardedDownRows
                        let chunkFloats = N * shardRows
                        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                        if N * hidden * 2 + chunkFloats * 4 <= 8_800 {
                            let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                            let shardPtr = UnsafePointer(
                                state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                            if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                                state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                            }
                            try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                                guard let gBase = gBuf.baseAddress else { return }
                                try ringColl.allReduceAndGatherInPlace(
                                    reducePointer: reducePtr,
                                    reduceCount: N * hidden,
                                    localShardPointer: shardPtr,
                                    shardCount: chunkFloats,
                                    gatheredOutPointer: gBase,
                                    layer: block.block,
                                    phase: .attention
                                )
                                for r in 0..<worldSize {
                                    let rSrc = gBase.advanced(by: r * chunkFloats)
                                    for t in 0..<N {
                                        memcpy(
                                            downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                            rSrc.advanced(by: t * shardRows),
                                            shardRows * 4
                                        )
                                    }
                                }
                            }
                        } else {
                            try allReduceInPlace(
                                buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                            if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                                state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                            }
                            try state.moeDownGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                                guard let rBase = recvRaw.baseAddress else { return }
                                try ringColl.allGatherRaw(
                                    local: state.moeDownShardBuf.contents(),
                                    output: rBase,
                                    chunkBytes: chunkFloats * 4,
                                    layer: UInt8(clamping: block.block)
                                )
                            }
                            state.moeDownGatherHostBuf.withUnsafeBufferPointer { gPtr in
                                guard let gBase = gPtr.baseAddress else { return }
                                for r in 0..<worldSize {
                                    let rSrc = gBase.advanced(by: r * chunkFloats)
                                    for t in 0..<N {
                                        memcpy(
                                            downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                            rSrc.advanced(by: t * shardRows),
                                            shardRows * 4
                                        )
                                    }
                                }
                            }
                        }
                    } else {
                        try allReduceInPlace(
                            buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                    }

                    guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
                        let wCB = try makeCommandBuffer()
                        guard let wEnc = context.makeDecodeComputeEncoder(wCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill noFFN encoder")
                        }
                        encodeWideWrite(
                            encoder: wEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            update: state.blockUpdateBuf,
                            connHandles: handles.attentionWide,
                            tokens: N,
                            maxForget: maxForget
                        )
                        wEnc.endEncoding()
                        try commitAndWait(wCB, label: "nano.slot\(slotID).superNoFFN.\(block.block)")
                        subStart += N
                        continue
                    }

                    switch ffnHandles {
                    case .dense(let denseH):
                        let dCB = try makeCommandBuffer()
                        guard let wEnc = context.makeDecodeComputeEncoder(dCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill dense encoder")
                        }
                        encodeWideWrite(
                            encoder: wEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            update: state.blockUpdateBuf,
                            connHandles: handles.attentionWide,
                            tokens: N,
                            maxForget: maxForget
                        )
                        encodeWideRead(
                            encoder: wEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            readHandles: ffnWide.read,
                            output: state.ffnNormedBuf,
                            tokens: N,
                            eps: eps
                        )
                        wEnc.endEncoding()
                        try encodeNanoBF16GEMM(
                            commandBuffer: dCB,
                            weightsOffset: denseH.w1.offset,
                            x: state.ffnNormedBuf,
                            y: state.ffnMidBuf,
                            rows: denseH.localIntermediateSize,
                            cols: hidden,
                            tokenCount: N
                        )
                        guard let aEnc = context.makeDecodeComputeEncoder(dCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill dense act encoder")
                        }
                        encodeClampedReLU2(
                            encoder: aEnc,
                            input: state.ffnMidBuf,
                            output: state.ffnActBuf,
                            count: N * denseH.localIntermediateSize
                        )
                        aEnc.endEncoding()
                        try encodeNanoBF16GEMM(
                            commandBuffer: dCB,
                            weightsOffset: denseH.w2.offset,
                            x: state.ffnActBuf,
                            y: state.blockUpdateBuf,
                            rows: hidden,
                            cols: denseH.localIntermediateSize,
                            tokenCount: N
                        )
                        try commitAndWait(dCB, label: "nano.slot\(slotID).superDense.\(block.block)")

                        try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .ffn)

                        let postCB = try makeCommandBuffer()
                        guard let pEnc = context.makeDecodeComputeEncoder(postCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create slot super-prefill post-dense encoder")
                        }
                        encodeWideWrite(
                            encoder: pEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            update: state.blockUpdateBuf,
                            connHandles: ffnWide,
                            tokens: N,
                            maxForget: maxForget
                        )
                        pEnc.endEncoding()
                        try commitAndWait(postCB, label: "nano.slot\(slotID).superDenseWrite.\(block.block)")

                    case .moe(let moeH):
                        let handleToWait = pendingBlockNVMeHandle
                        pendingBlockNVMeHandle = nil
                        try executePrefillMoE(
                            blockIndex: block.block,
                            attnWide: handles.attentionWide,
                            ffnWide: ffnWide,
                            handles: moeH,
                            tokens: N,
                            tokenRoutings: subRoutings,
                            slabOffsets: blockMoEOffsets,
                            nvmeHandle: handleToWait,
                            eps: eps,
                            maxForget: maxForget,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset
                        )
                    }

                    subStart += N
                }
            } catch {
                _ = try? pendingBlockNVMeHandle?.wait()
                throw error
            }
        }

        // 3. Advance `mtpDraftEngine` across all `M` tokens on Slot `0` when solo (`promoteToDecodeLRU`),
        //    then persist final token `(M - 1)`'s wide residual into `slot.wideStreamsBuf`:
        if slotID == 0,
            !hasMedia,
            let mtp = mtpDraftEngine,
            (basePosition == 0 && mtp.nextPosition == 0)
                || (basePosition > 0
                    && mtp.nextPosition == basePosition - 1
                    && mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden)
        {
            var subStart = 0
            while subStart < M {
                let N = min(B, M - subStart)
                let finalReadCB = try makeCommandBuffer()
                guard let fEnc = context.makeDecodeComputeEncoder(finalReadCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create slot0 super-prefill MTP readout encoder")
                }
                encodeWideRead(
                    encoder: fEnc,
                    streamsBuffer: state.superWideStreamsBuf,
                    streamsOffset: subStart * wideBytesPerToken,
                    readHandles: trunk.topLevel.finalReadLogitAndNorm,
                    output: state.mixerNormedBuf,
                    tokens: N,
                    eps: eps
                )
                fEnc.endEncoding()
                try commitAndWait(finalReadCB, label: "nano.slot0.superMTPFinalHiddens")

                let hiddensPtr = state.mixerNormedBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                if mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden {
                    mtpPendingEagleTokens.append(tokens[subStart])
                }
                for t in 0..<(N - 1) {
                    mtpPendingEagleTokens.append(tokens[subStart + t + 1])
                    mtpPendingEagleHiddens.append(
                        contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: t * hidden), count: hidden)
                    )
                }
                mtpPendingEagleHiddens.append(
                    contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: (N - 1) * hidden), count: hidden)
                )
                subStart += N
            }
            if !mtpPendingEagleTokens.isEmpty
                && mtpPendingEagleHiddens.count >= (mtpPendingEagleTokens.count + 1) * hidden
            {
                let drainCount = mtpPendingEagleTokens.count
                try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf in
                    guard let hBase = hBuf.baseAddress else { return }
                    try mtp.prefillEagleBatch(tokens: mtpPendingEagleTokens, targetHiddensPtr: hBase)
                }
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeFirst(drainCount * hidden)
            }
        } else if slotID == 0 {
            if mtpDraftEngine != nil && !hasMedia {
                mtpDesyncFallbackCount &+= 1
            }
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
        }

        memcpy(
            slot.wideStreamsBuf.contents(),
            state.superWideStreamsBuf.contents().advanced(by: (M - 1) * wideBytesPerToken),
            wideBytesPerToken
        )
        slot.processedTokens += M
        slot.processedTokenHistory.append(contentsOf: tokens)
        if slotID == 0 {
            memcpy(state.wideStreamsBuf.contents(), slot.wideStreamsBuf.contents(), wideBytesPerToken)
            deferredFinalTail = nil
            processedTokens = slot.processedTokens
            processedTokenHistory = slot.processedTokenHistory
        }

        captureSlotMilestonesIfNeeded(slot: slot)
    }

    /// Samples the initial post-prefill token on `slotID` (`stepIndex == 0`).
    /// Returns `nil` ONLY if `cancelSlot == true` (per-slot cooperative cancellation without closing the ring!).
    public func sampleSlotInitialToken(
        slotID: Int,
        stepIndex: Int = 0,
        cancelSlot: Bool = false
    ) throws -> Int? {
        let slot = try sessionSlot(slotID)
        if slotID == 0 {
            try flushDeferredFinalTailIfNeeded()
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
        var tok1: UInt32 = 1

        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create slot initial lmHead encoder")
        }
        enc.setComputePipelineState(pipelines.wideReadNormF32PSO)
        enc.setBuffer(slot.wideStreamsBuf, offset: 0, index: 0)
        enc.setBuffer(trunk.buffer, offset: trunk.topLevel.finalReadLogit.offset, index: 1)
        enc.setBuffer(trunk.buffer, offset: trunk.topLevel.finalNorm.offset, index: 2)
        enc.setBuffer(state.finalHiddenBuf, offset: 0, index: 3)
        enc.setBytes(&tok1, length: 4, index: 4)
        enc.setBytes(&epsVal, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: trunk.topLevel.lmHead.offset,
            x: state.finalHiddenBuf,
            xOffset: 0,
            y: state.localLogitsBuf,
            yOffset: 0,
            rows: trunk.topLevel.lmHeadLocalRows,
            cols: hidden
        )
        enc.endEncoding()
        try commitAndWait(cb, label: "nano.slot\(slotID).initialLMHead")
        if slotID == 0,
            let mtp = mtpDraftEngine,
            mtp.nextPosition == max(0, slot.processedTokens - 1),
            mtpPendingEagleTokens.isEmpty,
            mtpPendingEagleHiddens.isEmpty
        {
            let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
            mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
        }

        let stepSampling = Mistral5NanoServeSampling(
            temperature: slot.baseSampling.temperature,
            topK: slot.baseSampling.topK,
            topP: slot.baseSampling.topP,
            minP: slot.baseSampling.minP,
            seed: slot.baseSampling.seed &+ UInt64(stepIndex),
            captureLogprobs: slot.baseSampling.captureLogprobs,
            topLogprobs: slot.baseSampling.topLogprobs
        )
        let sampled = try sampleSingleSlotFromLocalLogits(
            slot: slot,
            localPtr: UnsafePointer(
                state.localLogitsBuf.contents().bindMemory(to: Float.self, capacity: trunk.topLevel.lmHeadLocalRows)),
            sampling: stepSampling,
            cancelSlot: cancelSlot
        )
        return sampled
    }

    /// Runs ONE speculative MTP v2 cycle on Slot `0` when `continuous-four` has `D == 1` active solo session
    /// (`mtpMaxDrafts in 1..3`), keeping `slot0.wideStreamsBuf`, `slot0.processedTokens`, and `slot0.processedTokenHistory`
    /// synchronized across all 4 ranks and returning `nil` ONLY when `(cancelMask & 1) != 0`!
    public func stepSlot0SpeculativeMTP(
        currentBonusToken: Int,
        stepIndex: Int,
        maxDrafts: Int,
        cancelSlot0: Bool
    ) throws -> (acceptedDrafts: [Int], nextBonusToken: Int)? {
        try ensureMultiSessionSlotsEnabled()
        let slot0 = try sessionSlot(0)
        deferredFinalTail = nil
        processedTokens = slot0.processedTokens
        processedTokenHistory = slot0.processedTokenHistory
        let wideBytes = 3 * Mistral5NanoModelGeometry.hiddenSize * 2
        let prevMaskActive = tokenMaskActive
        let prevMaskSource = tokenMaskSource
        tokenMaskActive = slot0.constraintActive
        tokenMaskSource = slot0.tokenMaskSource
        defer {
            tokenMaskActive = prevMaskActive
            tokenMaskSource = prevMaskSource
        }
        do {
            let res = try stepSpeculativeMTP(
                currentBonusToken: currentBonusToken,
                maxDrafts: maxDrafts,
                baseSampling: slot0.baseSampling,
                stepSeedBase: slot0.baseSampling.seed &+ UInt64(stepIndex),
                eosID: slot0.eosID,
                cancelRequested: cancelSlot0
            )
            memcpy(slot0.wideStreamsBuf.contents(), state.wideStreamsBuf.contents(), wideBytes)
            slot0.processedTokens = processedTokens
            slot0.processedTokenHistory = processedTokenHistory
            return res
        } catch is NanoGenerationControlError {
            memcpy(slot0.wideStreamsBuf.contents(), state.wideStreamsBuf.contents(), wideBytes)
            slot0.processedTokens = processedTokens
            slot0.processedTokenHistory = processedTokenHistory
            return nil
        }
    }

    /// Executes ONE true variable-`D` (`D = activeSlots.count in 1..4`, **zero dummy EOS lanes!**) lockstep
    /// multi-session decode + sampling step across all 40 decoder blocks (`Milestones M2–M3`):
    /// - **`D == 1` on Slot `0` (without MTP / with `K = 0`):** Dispatches `advanceSingleToken` (`72.7 ms/tok` = `13.75 tok/s`!)
    ///   with `0.0` multi-slot overhead!
    /// - **`D in 2..4` (or `D == 1` on Slots `1..3`):**
    ///   1. Batches `D` vocab-parallel embeddings into `1` `allReduceInPlace(D * 3072)`.
    ///   2. Reads the `2.20 GiB` BF16 trunk + `393 MiB` `lm_head` **ONCE** across all `D` sessions via
    ///      `8.0 KiB`-SRAM `nano_gemm_bf16_batch4_fast` (`4` TGs/core = `~4x` DRAM bandwidth efficiency!).
    ///   3. Deduplicates all `D x 10` routed experts into `U <= D x 10` unique slices per MoE block, launches
    ///      LBA-sorted `F_NOCACHE` `beginDecodeUnionLoad` BEFORE GDP/Sparse attention, runs CPU-AMX cross-slot
    ///      `L+1` lookahead prefetch, and executes grouped `mxfp4PrefillW1PSO` + `mxfp4VerifyW2DirectLUTPSO`!
    ///   4. Packs all `D_dcp` long-context (`> 2,048` .. `1M`) slots' DCP sparse queries & partials into **2 single
    ///      ring hops** per sparse block, and samples all `D` sessions in **1 single batched ring hop**!
    /// - Returns `[Int?]` of length `D`, where entry `i` is `nil` iff slot `activeSlots[i]` requested per-slot
    ///   disconnect cancellation (`(cancelMask & (1 << slotID)) != 0`), allowing the other `D - 1` sessions to
    ///   continue without interruption!
    public func stepMultiSessionDecode(
        activeSlots: [Int],
        inputTokens: [Int],
        stepIndices: [Int],
        cancelMask: UInt8 = 0
    ) throws -> [Int?] {
        let res = try stepMultiSessionDecodeWithContinuation(
            activeSlots: activeSlots,
            inputTokens: inputTokens,
            stepIndices: stepIndices,
            cancelMask: cancelMask,
            localContinuation: nil
        )
        return res.tokens
    }

    /// Lockstep batched `D`-slot decode step that optionally piggybacks an 8-byte `NextStepContinuation` trailer
    /// onto Rank 0's contribution in the final greedy / `min_p` sampling `allGatherRaw` (`V3-IDEA-74`).
    /// When `localContinuation == nil` (or when constrained/logprob/non-`min_p` fallback sampling runs), the wire
    /// format is unchanged and `receivedContinuation` is `.none`.
    public func stepMultiSessionDecodeWithContinuation(
        activeSlots: [Int],
        inputTokens: [Int],
        stepIndices: [Int],
        cancelMask: UInt8 = 0,
        localContinuation: Mistral5NanoServeControl.NextStepContinuation?
    ) throws -> (tokens: [Int?], continuation: Mistral5NanoServeControl.NextStepContinuation) {
        let D = activeSlots.count
        guard D >= 1, D <= NanoSessionSlot.maxSlots,
            inputTokens.count == D,
            stepIndices.count == D
        else {
            throw Mistral5NanoMetalError.invalidBuffer("stepMultiSessionDecode requires 1..4 matching slots/tokens/steps")
        }
        try ensureMultiSessionSlotsEnabled()
        let slots = try activeSlots.map { try sessionSlot($0) }
        for s in slots {
            guard s.processedTokens < state.contextLimit else {
                throw Mistral5NanoMetalError.invalidBuffer("slot \(s.slotID) exceeded context limit (\(state.contextLimit))")
            }
        }

        // Fast `D == 1` single-stream path on Slot `0` (NOTE: `advanceSingleToken` advances `inputTokens[0]` from its OWN
        // fresh `wideInit(emb(inputTokens[0]))` against `state`'s GDP/KV/indexer state, so `processedTokens` just needs to match `slot0.processedTokens`!):
        if D == 1 && activeSlots[0] == 0 {
            let slot0 = slots[0]
            let wideBytes = 3 * Mistral5NanoModelGeometry.hiddenSize * 2
            deferredFinalTail = nil
            processedTokens = slot0.processedTokens
            processedTokenHistory = slot0.processedTokenHistory
            try advanceSingleToken(token: inputTokens[0])
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
            let cb = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(cb) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create D=1 slot0 lmHead encoder")
            }
            if let tail = deferredFinalTail {
                deferredFinalTail = nil
                switch tail.kind {
                case .wideWrite(let conn):
                    encodeWideWrite(encoder: enc, streamsOffset: 0, update: state.blockUpdateBuf, connHandles: conn, tokens: 1, maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget))
                case .moeFinish(let prevMoE, let prevFFNWide):
                    var dim768: UInt32 = 768
                    var tok1: UInt32 = 1
                    enc.setComputePipelineState(pipelines.rmsNormBatchPSO)
                    enc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
                    enc.setBuffer(trunk.buffer, offset: prevMoE.latentNorm.offset, index: 1)
                    enc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
                    enc.setBytes(&dim768, length: 4, index: 3)
                    enc.setBytes(&tok1, length: 4, index: 4)
                    enc.setBytes(&epsVal, length: 4, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    dispatchNanoBF16GEMV(encoder: enc, weightsOffset: prevMoE.up.offset, x: state.moeLatentNormedBuf, xOffset: 0, y: state.blockUpdateBuf, yOffset: 0, rows: hidden, cols: 768)
                    MetalOps.dispatchAddInplaceF32(context: context, encoder: enc, dst: state.blockUpdateBuf, src: state.moeCombinedReduceBuf, srcOffset: 768 * 4, count: hidden)
                    encodeWideWrite(encoder: enc, streamsOffset: 0, update: state.blockUpdateBuf, connHandles: prevFFNWide, tokens: 1, maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget))
                case .moeWideAddSharedOnly(let prevFFNWide):
                    MetalOps.dispatchAddInplaceF32(context: context, encoder: enc, dst: state.blockUpdateBuf, src: state.moeCombinedReduceBuf, srcOffset: 768 * 4, count: hidden)
                    encodeWideWrite(encoder: enc, streamsOffset: 0, update: state.blockUpdateBuf, connHandles: prevFFNWide, tokens: 1, maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget))
                }
            }
            var tok1: UInt32 = 1
            enc.setComputePipelineState(pipelines.wideReadNormF32PSO)
            enc.setBuffer(state.wideStreamsBuf, offset: 0, index: 0)
            enc.setBuffer(trunk.buffer, offset: trunk.topLevel.finalReadLogit.offset, index: 1)
            enc.setBuffer(trunk.buffer, offset: trunk.topLevel.finalNorm.offset, index: 2)
            enc.setBuffer(state.finalHiddenBuf, offset: 0, index: 3)
            enc.setBytes(&tok1, length: 4, index: 4)
            enc.setBytes(&epsVal, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: trunk.topLevel.lmHead.offset,
                x: state.finalHiddenBuf,
                xOffset: 0,
                y: state.localLogitsBuf,
                yOffset: 0,
                rows: trunk.topLevel.lmHeadLocalRows,
                cols: hidden
            )
            enc.endEncoding()
            try commitAndWait(cb, label: "nano.slot0.finalLMHead")

            memcpy(slot0.wideStreamsBuf.contents(), state.wideStreamsBuf.contents(), wideBytes)
            slot0.processedTokens = processedTokens
            slot0.processedTokenHistory = processedTokenHistory
            if let mtp = mtpDraftEngine,
                mtp.nextPosition == max(0, slot0.processedTokens - 1),
                mtpPendingEagleTokens.isEmpty,
                mtpPendingEagleHiddens.isEmpty
            {
                let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
            }

            let s0 = Mistral5NanoServeSampling(
                temperature: slot0.baseSampling.temperature,
                topK: slot0.baseSampling.topK,
                topP: slot0.baseSampling.topP,
                minP: slot0.baseSampling.minP,
                seed: slot0.baseSampling.seed &+ UInt64(stepIndices[0]),
                captureLogprobs: slot0.baseSampling.captureLogprobs,
                topLogprobs: slot0.baseSampling.topLogprobs
            )
            let singleRes = try sampleSingleSlotFromLocalLogitsWithContinuation(
                slot: slot0,
                localPtr: UnsafePointer(
                    state.localLogitsBuf.contents().bindMemory(to: Float.self, capacity: trunk.topLevel.lmHeadLocalRows)),
                sampling: s0,
                cancelSlot: (cancelMask & 1) != 0,
                localContinuation: localContinuation
            )
            return (tokens: [singleRes.token], continuation: singleRes.continuation)
        }

        // Batched `D`-Slot (`D in 1..4`) Forward Pass:
        if slots.contains(where: { $0.slotID == 0 }) {
            try flushDeferredFinalTailIfNeeded()
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        let wideBytes = 3 * hidden * 2

        // 1. Batched vocab-parallel embeddings (`D * 3072` floats in `1` ring all-reduce!):
        let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: D * hidden)
        for lane in 0..<D {
            try embeddings.writeLocalEmbedding(token: inputTokens[lane], into: embPtr.advanced(by: lane * hidden))
        }
        try allReduceInPlace(buffer: state.embeddingBatchBuf, count: D * hidden, layer: 0xFF, phase: .attention)

        let initCB = try makeCommandBuffer()
        try encodeWideInit(tokens: D, into: initCB)
        try commitAndWait(initCB, label: "nano.multi\(D).wideInit")

        enum PendingMultiTail {
            case wideWrite(conn: NanoWideConnectionHandles)
            case moeFinish(moeH: NanoMoEFFNHandles, ffnWide: NanoWideConnectionHandles)
        }
        var pendingTail: PendingMultiTail?
        let latBytes = D * 768 * 4

        func encodePendingMultiTail(into enc: MTLComputeCommandEncoder) {
            guard let tail = pendingTail else { return }
            pendingTail = nil
            switch tail {
            case .wideWrite(let conn):
                encodeWideWrite(
                    encoder: enc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: conn,
                    tokens: D,
                    maxForget: maxForget
                )
            case .moeFinish(let prevMoE, let prevFFNWide):
                var dim768: UInt32 = 768
                var tokD = UInt32(D)
                var epsVal = eps
                enc.setComputePipelineState(pipelines.rmsNormBatchPSO)
                enc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
                enc.setBuffer(trunk.buffer, offset: prevMoE.latentNorm.offset, index: 1)
                enc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
                enc.setBytes(&dim768, length: 4, index: 3)
                enc.setBytes(&tokD, length: 4, index: 4)
                enc.setBytes(&epsVal, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: D, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                dispatchVerifyBatchBF16(
                    encoder: enc,
                    weightsOffset: prevMoE.up.offset,
                    x: state.moeLatentNormedBuf,
                    y: state.blockUpdateBuf,
                    rows: hidden,
                    cols: 768,
                    tokens: D
                )
                MetalOps.dispatchAddInplaceF32(
                    context: context,
                    encoder: enc,
                    dst: state.blockUpdateBuf,
                    src: state.moeCombinedReduceBuf,
                    srcOffset: latBytes,
                    count: D * hidden
                )
                encodeWideWrite(
                    encoder: enc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: prevFFNWide,
                    tokens: D,
                    maxForget: maxForget
                )
            }
        }

        // 2. 40-block `D`-slot forward pass (`nano_gemm_bf16_batch4_fast` + deduplicated union MXFP4 + 1-hop DCP):
        for index in geometry.blocks.indices {
            let block = geometry.blocks[index]
            let handles = trunk.blocks[index]

            var routings: [Mistral5NanoRouterResult] = []
            var unionOffsets: [Int: UInt64] = [:]
            var unionHandle: NVMeAsyncReadHandle?

            if case .gdp(let gdpH) = handles.attention {
                let openCB = try makeCommandBuffer()
                guard let rEnc = context.makeDecodeComputeEncoder(openCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot GDP open encoder")
                }
                encodePendingMultiTail(into: rEnc)
                encodeWideRead(
                    encoder: rEnc,
                    streamsOffset: 0,
                    readHandles: handles.attentionWide.read,
                    output: state.mixerNormedBuf,
                    tokens: D,
                    eps: eps
                )
                if let shortW = handles.shortcutWide {
                    encodeWideRead(
                        encoder: rEnc,
                        streamsOffset: 0,
                        readHandles: shortW,
                        output: state.shortcutNormedBuf,
                        tokens: D,
                        eps: eps
                    )
                }
                var hasMoE = false
                if case .moe(let moeH) = handles.ffn {
                    hasMoE = true
                    if moeH.shardedDownRows > 0 {
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.gateOffset,
                            x: state.shortcutNormedBuf,
                            y: state.moeSharedOutBuf,
                            rows: Mistral5NanoModelGeometry.routedExperts,
                            cols: hidden,
                            tokens: D
                        )
                    } else {
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.fusedDownGate.offset,
                            x: state.shortcutNormedBuf,
                            y: state.moeDownGateBuf,
                            rows: 1_280,
                            cols: hidden,
                            tokens: D
                        )
                    }
                }
                var routerTicket: UInt64 = 0
                if hasMoE {
                    rEnc.endEncoding()
                    routerTicket = context.encodeRouterReadySignal(into: openCB)
                    guard let gEnc = context.makeDecodeComputeEncoder(openCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot GDP body encoder")
                    }
                    if case .moe(let moeH) = handles.ffn, moeH.shardedDownRows > 0 {
                        dispatchVerifyBatchBF16(
                            encoder: gEnc,
                            weightsOffset: moeH.downOffset,
                            x: state.shortcutNormedBuf,
                            y: state.moeDownShardBuf,
                            rows: moeH.shardedDownRows,
                            cols: hidden,
                            tokens: D
                        )
                    }
                    try encodeMultiSlotGDP(into: gEnc, slots: slots, blockIndex: block.block, handles: gdpH)
                    gEnc.endEncoding()
                } else {
                    try encodeMultiSlotGDP(into: rEnc, slots: slots, blockIndex: block.block, handles: gdpH)
                    rEnc.endEncoding()
                }

                let gdpDoneTicket = context.commitAsyncWithTicket(openCB)
                do {
                    if hasMoE, case .moe(let moeH) = handles.ffn {
                        context.waitRouterTicket(routerTicket, fallbackCommandBuffer: openCB, isMidMegaCB: true)
                        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: D * 1_280)
                        if moeH.shardedDownRows > 0 {
                            let gateSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: D * 512)
                            for lane in 0..<D {
                                memcpy(downGateBase.advanced(by: lane * 1_280 + 768), gateSrc.advanced(by: lane * 512), 512 * 4)
                            }
                        }
                        routings.reserveCapacity(D)
                        for lane in 0..<D {
                            let r = try Mistral5NanoRouterCPU.routeFromPointer(
                                logitsPtr: downGateBase.advanced(by: lane * 1_280 + 768),
                                biases: moeH.routerBiasesCPU,
                                topKLimit: qualityProfile.decodeActiveExperts,
                                cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                            )
                            routings.append(r)
                        }
                        if let traceRec = v2TraceRecorder {
                            traceRec.recordBatch(
                                blockIndex: block.block,
                                routings: routings,
                                shortcutFloat32Ptr: UnsafePointer(
                                    state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: D * hidden)
                                ),
                                tokenCount: D
                            )
                        }
                        let prepared = try experts.beginDecodeUnionLoad(
                            block: block.block,
                            uniqueSortedExperts: Mistral5NanoRouterCPU.unionSorted512(routings)
                        )
                        unionOffsets = prepared.offsets
                        unionHandle = prepared.handle

                        if let amxSpecRouter,
                            let nextIdx = nextMoEBlockIndex[index],
                            case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                            let nextShortW = trunk.blocks[nextIdx].shortcutWide
                        {
                            amxSpecRouter.submitPrefillCrossBlockLookahead(
                                wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                                tokenCount: D,
                                nextProbe: NanoAMXSpeculativeRouter.ProbeSpec(
                                    targetBlockNumber: geometry.blocks[nextIdx].block,
                                    readLogitOffset: nextShortW.readLogit.offset,
                                    normWeightOffset: nextShortW.normWeight.offset,
                                    gateWeightOffset: nextMoEH.gateOffset,
                                    biases: nextMoEH.routerBiasesCPU,
                                    scanCount: 12,
                                    maxPrefetch: min(12, max(6, D * 3)),
                                    maxInFlightCap: 16
                                )
                            )
                        }
                    }

                    guard context.waitCompletionTicketFast(gdpDoneTicket, fallbackCommandBuffer: openCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            openCB.error?.localizedDescription ?? "nano.multi.gdp.\(block.block)"
                        )
                    }
                } catch {
                    _ = context.waitCompletionTicketFast(gdpDoneTicket, fallbackCommandBuffer: openCB)
                    _ = try? unionHandle?.wait()
                    throw error
                }
            } else if case .sparse(let sparseH) = handles.attention {
                let readCB = try makeCommandBuffer()
                guard let rEnc = context.makeDecodeComputeEncoder(readCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot sparse read encoder")
                }
                encodePendingMultiTail(into: rEnc)
                encodeWideRead(
                    encoder: rEnc,
                    streamsOffset: 0,
                    readHandles: handles.attentionWide.read,
                    output: state.mixerNormedBuf,
                    tokens: D,
                    eps: eps
                )
                if let shortW = handles.shortcutWide {
                    encodeWideRead(
                        encoder: rEnc,
                        streamsOffset: 0,
                        readHandles: shortW,
                        output: state.shortcutNormedBuf,
                        tokens: D,
                        eps: eps
                    )
                }
                if case .moe(let moeH) = handles.ffn {
                    if moeH.shardedDownRows > 0 {
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.downOffset,
                            x: state.shortcutNormedBuf,
                            y: state.moeDownShardBuf,
                            rows: moeH.shardedDownRows,
                            cols: hidden,
                            tokens: D
                        )
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.gateOffset,
                            x: state.shortcutNormedBuf,
                            y: state.moeSharedOutBuf,
                            rows: Mistral5NanoModelGeometry.routedExperts,
                            cols: hidden,
                            tokens: D
                        )
                    } else {
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.fusedDownGate.offset,
                            x: state.shortcutNormedBuf,
                            y: state.moeDownGateBuf,
                            rows: 1_280,
                            cols: hidden,
                            tokens: D
                        )
                    }
                }
                rEnc.endEncoding()
                try commitAndWait(readCB, label: "nano.multi.sparseRead.\(block.block)")

                if case .moe(let moeH) = handles.ffn {
                    let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: D * 1_280)
                    if moeH.shardedDownRows > 0 {
                        let gateSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: D * 512)
                        for lane in 0..<D {
                            memcpy(downGateBase.advanced(by: lane * 1_280 + 768), gateSrc.advanced(by: lane * 512), 512 * 4)
                        }
                    }
                    routings.reserveCapacity(D)
                    for lane in 0..<D {
                        let r = try Mistral5NanoRouterCPU.routeFromPointer(
                            logitsPtr: downGateBase.advanced(by: lane * 1_280 + 768),
                            biases: moeH.routerBiasesCPU,
                            topKLimit: qualityProfile.decodeActiveExperts,
                            cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                        )
                        routings.append(r)
                    }
                    if let traceRec = v2TraceRecorder {
                        traceRec.recordBatch(
                            blockIndex: block.block,
                            routings: routings,
                            shortcutFloat32Ptr: UnsafePointer(
                                state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: D * hidden)
                            ),
                            tokenCount: D
                        )
                    }
                    let prepared = try experts.beginDecodeUnionLoad(
                        block: block.block,
                        uniqueSortedExperts: Mistral5NanoRouterCPU.unionSorted512(routings)
                    )
                    unionOffsets = prepared.offsets
                    unionHandle = prepared.handle
                }

                do {
                    try executeMultiSlotSparse(
                        slots: slots,
                        blockIndex: block.block,
                        handles: sparseH
                    )
                    if case .moe = handles.ffn,
                        let amxSpecRouter,
                        let nextIdx = nextMoEBlockIndex[index],
                        case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                        let nextShortW = trunk.blocks[nextIdx].shortcutWide
                    {
                        amxSpecRouter.submitPrefillCrossBlockLookahead(
                            wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                            tokenCount: D,
                            nextProbe: NanoAMXSpeculativeRouter.ProbeSpec(
                                targetBlockNumber: geometry.blocks[nextIdx].block,
                                readLogitOffset: nextShortW.readLogit.offset,
                                normWeightOffset: nextShortW.normWeight.offset,
                                gateWeightOffset: nextMoEH.gateOffset,
                                biases: nextMoEH.routerBiasesCPU,
                                scanCount: 12,
                                maxPrefetch: min(12, max(6, D * 3)),
                                maxInFlightCap: 16
                            )
                        )
                    }
                } catch {
                    _ = try? unionHandle?.wait()
                    throw error
                }
            }

            // Attention Ring All-Reduce (+ piggybacked `D * 192` sharded `down_proj` gather in ONE raw-L2 hop!):
            do {
                if case .moe(let moeH) = handles.ffn,
                    moeH.shardedDownRows > 0,
                    let ringColl = collectives as? Mistral5NanoRingCollectives
                {
                    let shardRows = moeH.shardedDownRows
                    let chunkFloats = D * shardRows
                    let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: D * hidden)
                    let shardPtr = UnsafePointer(
                        state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                    let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: D * 1_280)
                    if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                        state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                    }
                    try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                        guard let gBase = gBuf.baseAddress else { return }
                        try ringColl.allReduceAndGatherInPlace(
                            reducePointer: reducePtr,
                            reduceCount: D * hidden,
                            localShardPointer: shardPtr,
                            shardCount: chunkFloats,
                            gatheredOutPointer: gBase,
                            layer: block.block,
                            phase: .attention
                        )
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for lane in 0..<D {
                                memcpy(
                                    downGateBase.advanced(by: lane * 1_280 + r * shardRows),
                                    rSrc.advanced(by: lane * shardRows),
                                    shardRows * 4
                                )
                            }
                        }
                    }
                } else {
                    try allReduceInPlace(
                        buffer: state.blockUpdateBuf, count: D * hidden, layer: block.block, phase: .attention)
                }
            } catch {
                _ = try? unionHandle?.wait()
                throw error
            }

            guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
                pendingTail = .wideWrite(conn: handles.attentionWide)
                continue
            }

            switch ffnHandles {
            case .dense(let denseH):
                let dCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot dense encoder")
                }
                encodeWideWrite(
                    encoder: dEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: handles.attentionWide,
                    tokens: D,
                    maxForget: maxForget
                )
                encodeWideRead(
                    encoder: dEnc,
                    streamsOffset: 0,
                    readHandles: ffnWide.read,
                    output: state.ffnNormedBuf,
                    tokens: D,
                    eps: eps
                )
                dispatchVerifyBatchBF16(
                    encoder: dEnc,
                    weightsOffset: denseH.w1.offset,
                    x: state.ffnNormedBuf,
                    y: state.ffnMidBuf,
                    rows: denseH.localIntermediateSize,
                    cols: hidden,
                    tokens: D
                )
                encodeClampedReLU2(
                    encoder: dEnc,
                    input: state.ffnMidBuf,
                    output: state.ffnActBuf,
                    count: D * denseH.localIntermediateSize
                )
                dispatchVerifyBatchBF16(
                    encoder: dEnc,
                    weightsOffset: denseH.w2.offset,
                    x: state.ffnActBuf,
                    y: state.blockUpdateBuf,
                    rows: hidden,
                    cols: denseH.localIntermediateSize,
                    tokens: D
                )
                dEnc.endEncoding()
                try commitAndWait(dCB, label: "nano.multi.denseFFN.\(block.block)")

                try allReduceInPlace(buffer: state.blockUpdateBuf, count: D * hidden, layer: block.block, phase: .ffn)
                pendingTail = .wideWrite(conn: ffnWide)

            case .moe(let moeH):
                let deferredMoE = try executeVerifyMoE(
                    blockIndex: block.block,
                    attnWide: handles.attentionWide,
                    ffnWide: ffnWide,
                    handles: moeH,
                    tokens: D,
                    tokenRoutings: routings,
                    slabOffsets: unionOffsets,
                    nvmeHandle: unionHandle,
                    eps: eps,
                    maxForget: maxForget
                )
                if deferredMoE {
                    pendingTail = .moeFinish(moeH: moeH, ffnWide: ffnWide)
                }
            }
        }

        // 3. Flush final block's deferred tail + compute `[D, 3072]` final hiddens + `[D, 65536]` local `lm_head` logits
        //    in ONE single `batch4_fast` pass (`393 MiB` `lm_head` read ONCE for all `D` sessions!):
        let finalCB = try makeCommandBuffer()
        guard let fEnc = context.makeDecodeComputeEncoder(finalCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot final readout + lmHead encoder")
        }
        encodePendingMultiTail(into: fEnc)
        encodeWideRead(
            encoder: fEnc,
            streamsOffset: 0,
            readHandles: trunk.topLevel.finalReadLogitAndNorm,
            output: state.verifyFinalHiddenBuf,
            tokens: D,
            eps: eps
        )
        dispatchVerifyBatchBF16(
            encoder: fEnc,
            weightsOffset: trunk.topLevel.lmHead.offset,
            x: state.verifyFinalHiddenBuf,
            y: state.verifyLocalLogitsBuf,
            rows: trunk.topLevel.lmHeadLocalRows,
            cols: hidden,
            tokens: D
        )
        fEnc.endEncoding()
        try commitAndWait(finalCB, label: "nano.multi.finalLMHead")

        // 4. Save updated `[3 x 3072]` BF16 wide residuals + token history back into each active `NanoSessionSlot`:
        for (lane, slot) in slots.enumerated() {
            let oldProcessed = slot.processedTokens
            memcpy(
                slot.wideStreamsBuf.contents(),
                state.wideStreamsBuf.contents().advanced(by: lane * wideBytes),
                wideBytes
            )
            slot.processedTokens += 1
            slot.processedTokenHistory.append(inputTokens[lane])
            if slot.slotID == 0 {
                memcpy(state.wideStreamsBuf.contents(), slot.wideStreamsBuf.contents(), wideBytes)
                deferredFinalTail = nil
                processedTokens = slot.processedTokens
                processedTokenHistory = slot.processedTokenHistory
                if mtpDraftEngine != nil {
                    let hiddenBase = state.verifyFinalHiddenBuf.contents()
                        .advanced(by: lane * hidden * 4)
                        .assumingMemoryBound(to: Float.self)
                    let laneHidden = Array(
                        UnsafeBufferPointer(start: hiddenBase, count: hidden))
                    try advanceSlot0MTPAfterMultiSessionStep(
                        inputToken: inputTokens[lane],
                        hidden: laneHidden,
                        previousProcessedTokens: oldProcessed)
                }
            }
        }

        // 5. Batched Single-Hop `D`-Slot Distributed Sampling (`Milestone M2.4` + `V3-IDEA-74` continuation trailer):
        return try sampleMultiSlotBatch(
            slots: slots,
            stepIndices: stepIndices,
            cancelMask: cancelMask,
            localContinuation: localContinuation
        )
    }

    // MARK: - Internal Multi-Session GDP, Sparse & Sampling Helpers

    private func encodeMultiSlotGDP(
        into enc: MTLComputeCommandEncoder,
        slots: [NanoSessionSlot],
        blockIndex: Int,
        handles: NanoGDPHandles
    ) throws {
        let D = slots.count
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        dispatchVerifyBatchBF16(
            encoder: enc,
            weightsOffset: handles.fusedProjection.offset,
            x: state.mixerNormedBuf,
            y: state.gdpFusedProjBuf,
            rows: 4_632,
            cols: hidden,
            tokens: D
        )
        for (lane, slot) in slots.enumerated() {
            guard
                let qConv = slot.gdpQConvStates[blockIndex],
                let kConv = slot.gdpKConvStates[blockIndex],
                let vConv = slot.gdpVConvStates[blockIndex],
                let recState = slot.gdpRecurrentStates[blockIndex]
            else {
                throw Mistral5NanoMetalError.invalidBuffer("missing GDP state for slot \(slot.slotID) block \(blockIndex)")
            }
            encodeGDPSequenceStep(
                encoder: enc,
                handles: handles,
                fusedBuffer: state.gdpFusedProjBuf,
                fusedBaseOffset: lane * 4_632 * 4,
                qConvState: qConv,
                kConvState: kConv,
                vConvState: vConv,
                recurrentState: recState,
                normedOutBuffer: state.gdpNormedBatchBuf,
                normedOutOffset: lane * 384 * 4
            )
        }
        dispatchVerifyBatchBF16(
            encoder: enc,
            weightsOffset: handles.wo.offset,
            x: state.gdpNormedBatchBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 384,
            tokens: D
        )
    }

    private func executeMultiSlotSparse(
        slots: [NanoSessionSlot],
        blockIndex: Int,
        handles: NanoSparseHandles
    ) throws {
        let D = slots.count
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = qualityProfile.dsaWindowTokens
        let anyLong = slots.contains { ($0.processedTokens + 1) > topK }

        // 1. Batched BF16 projection (`[D, 1668]`) + pack K/V + normalize/pack indexer key across all `D` slots in ONE CB!
        let projCB = try makeCommandBuffer()
        guard let pEnc = context.makeDecodeComputeEncoder(projCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot sparse proj encoder")
        }
        dispatchVerifyBatchBF16(
            encoder: pEnc,
            weightsOffset: handles.fusedQKVIndexerKW.offset,
            x: state.mixerNormedBuf,
            y: state.sparseFusedProjBuf,
            rows: 1_668,
            cols: hidden,
            tokens: D
        )
        var totalProj = UInt32(D * 1_668)
        pEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        pEnc.setBytes(&totalProj, length: 4, index: 1)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (D * 1_668 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var cols512: UInt32 = 512
        var rowsD = UInt32(D)
        var stride1668: UInt32 = 1_668
        pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
        pEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        pEnc.setBytes(&cols512, length: 4, index: 2)
        pEnc.setBytes(&rowsD, length: 4, index: 3)
        pEnc.setBytes(&stride1668, length: 4, index: 4)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (D * 512 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var dim128: UInt32 = 128
        var epsLN: Float = 1e-6
        pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
        pEnc.setBuffer(trunk.buffer, offset: handles.kNormWeight.offset, index: 1)
        pEnc.setBuffer(trunk.buffer, offset: handles.kNormBias.offset, index: 2)
        pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
        pEnc.setBytes(&dim128, length: 4, index: 4)
        pEnc.setBytes(&rowsD, length: 4, index: 5)
        pEnc.setBytes(&epsLN, length: 4, index: 6)
        pEnc.setBytes(&stride1668, length: 4, index: 7)
        pEnc.dispatchThreadgroups(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
        pEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
        pEnc.setBytes(&dim128, length: 4, index: 2)
        pEnc.setBytes(&rowsD, length: 4, index: 3)
        pEnc.setBytes(&dim128, length: 4, index: 4)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (D * 128 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )

        if anyLong {
            var dim3072 = UInt32(hidden)
            pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
            pEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
            pEnc.setBuffer(trunk.buffer, offset: handles.qInputNormWeight.offset, index: 1)
            pEnc.setBuffer(trunk.buffer, offset: handles.qInputNormBias.offset, index: 2)
            pEnc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
            pEnc.setBytes(&dim3072, length: 4, index: 4)
            pEnc.setBytes(&rowsD, length: 4, index: 5)
            pEnc.setBytes(&epsLN, length: 4, index: 6)
            pEnc.setBytes(&dim3072, length: 4, index: 7)
            pEnc.dispatchThreadgroups(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            dispatchVerifyBatchBF16(
                encoder: pEnc,
                weightsOffset: handles.indexerWQB.offset,
                x: state.sparseLNOutBuf,
                y: state.sparseIdxQueryBuf,
                rows: 512,
                cols: hidden,
                tokens: D
            )
            var totalQ = UInt32(D * 512)
            pEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            pEnc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
            pEnc.setBytes(&totalQ, length: 4, index: 1)
            pEnc.dispatchThreadgroups(
                MTLSize(width: (D * 512 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
            var cols4: UInt32 = 4
            pEnc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
            pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
            pEnc.setBytes(&scaleW, length: 4, index: 1)
            pEnc.setBytes(&cols4, length: 4, index: 2)
            pEnc.setBytes(&rowsD, length: 4, index: 3)
            pEnc.setBytes(&stride1668, length: 4, index: 4)
            pEnc.dispatchThreadgroups(
                MTLSize(width: (D * 4 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
        pEnc.endEncoding()
        try commitAndWait(projCB, label: "nano.multi.sparseProj.\(blockIndex)")

        let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: D * 512)
        let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: D * 128)
        let fusedBase = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: D * 1_668)

        // Append K/V + owned indexer keys for each slot, and partition into short-context (`allVisible`) vs `DCP` lanes!
        var shortLanes: [Int] = []
        var dcpLanes: [Int] = []
        for (lane, slot) in slots.enumerated() {
            guard
                let kvStore = slot.sparseKVStores[blockIndex],
                let idxStore = slot.sparseIndexerKeys[blockIndex]
            else {
                throw Mistral5NanoMetalError.invalidBuffer("missing sparse store for slot \(slot.slotID) block \(blockIndex)")
            }
            let pos = slot.processedTokens
            let owns = Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize)
            let kvPtr = kvPackBase.advanced(by: lane * 512)
            if owns {
                _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: lane * 128))
                try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
            }
            if pos < topK {
                try kvStore.appendReplicatedIfWithinLimit(
                    globalPosition: pos,
                    keyBF16: kvPtr,
                    valueBF16: kvPtr.advanced(by: 256)
                )
            }
            if (pos + 1) <= topK && kvStore.allVisibleCount >= pos + 1 {
                shortLanes.append(lane)
            } else {
                dcpLanes.append(lane)
            }
        }

        // 2a. Short-context (`<= 2,048`) lanes: ZERO sparse ring gathers! Execute all short lanes in ONE CB!
        if !shortLanes.isEmpty {
            let sCB = try makeCommandBuffer()
            guard let sEnc = context.makeDecodeComputeEncoder(sCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot allVis sparse encoder")
            }
            for lane in shortLanes {
                let slot = slots[lane]
                guard let kvStore = slot.sparseKVStores[blockIndex] else { continue }
                pipelines.encodeCoalescedSparseAttention(
                    encoder: sEnc,
                    qBuffer: state.sparseFusedProjBuf,
                    qOffset: lane * 1_668 * 4,
                    keysBuffer: kvStore.replicatedKeysBuffer,
                    valuesBuffer: kvStore.replicatedValuesBuffer,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.sparseAttnOutBuf,
                    outOffset: lane * 1_024 * 4,
                    count: slot.processedTokens + 1,
                    heads: 4,
                    compressionMode: kvStore.compressionMode
                )
            }
            sEnc.endEncoding()
            try commitAndWait(sCB, label: "nano.multi.sparseAllVis.\(blockIndex)")
        }

        // 2b. Long-context (`> 2,048` .. `1M`) DCP lanes (`D_dcp = dcpLanes.count`):
        //     Pack ALL `D_dcp` stage records (`D_dcp * 20,480 B`) into ONE single `allGatherRaw` ring hop,
        //     run overlapped hot+cold KV gather per lane, and pack ALL `D_dcp` partial+LSE records (`D_dcp * 16,448 B`)
        //     into ONE single `allGatherRaw` ring hop (`Milestone M2.3`)!
        if !dcpLanes.isEmpty {
            if let ringColl = collectives as? Mistral5NanoRingCollectives {
                let dcpN = dcpLanes.count
                var maxKeyCount = 0
                var laneKeyCounts = [Int](repeating: 0, count: dcpN)
                for (dIdx, lane) in dcpLanes.enumerated() {
                    let kc = slots[lane].sparseIndexerKeys[blockIndex]?.count ?? 0
                    laneKeyCounts[dIdx] = kc
                    if kc > maxKeyCount { maxKeyCount = kc }
                }
                let maxGlobalPos = dcpLanes.map { slots[$0].processedTokens }.max() ?? topK
                let maxPossibleKeys = ((maxGlobalPos + worldSize) / worldSize) + 2
                let candCap = min(topK, max(16, (maxPossibleKeys + 7) & ~7))
                let stageRecBytes = candCap * 8 + 1_024 * 4
                let stageChunkBytes = dcpN * stageRecBytes

                if maxKeyCount > 0 {
                    try state.ensureIndexerScratchCapacity(device: context.device, keyCount: dcpN * maxKeyCount, context: context)
                    let iCB = try makeCommandBuffer()
                    guard let iEnc = context.makeDecodeComputeEncoder(iCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot batched idxScore encoder")
                    }
                    for (dIdx, lane) in dcpLanes.enumerated() {
                        let keyCount = laneKeyCounts[dIdx]
                        guard keyCount > 0, let idxStore = slots[lane].sparseIndexerKeys[blockIndex] else { continue }
                        pipelines.encodeIndexerScores(
                            encoder: iEnc,
                            queryBuffer: state.sparseIdxQueryBuf,
                            queryOffset: lane * 512 * 4,
                            weightsBuffer: state.sparseFusedProjBuf,
                            weightsOffset: (lane * 1_668 + 1_664) * 4,
                            keyStorage: idxStore,
                            keyCount: keyCount,
                            scoresBuffer: state.indexerScoresBuf,
                            scoresOffset: dIdx * maxKeyCount * 4
                        )
                    }
                    iEnc.endEncoding()
                    for dIdx in 0..<dcpN {
                        let keyCount = laneKeyCounts[dIdx]
                        if keyCount > topK {
                            try MetalOps.encodeQSAIndexerSelect(
                                context: context,
                                commandBuffer: iCB,
                                scores: state.indexerScoresBuf,
                                scoresOffset: dIdx * maxKeyCount * 4,
                                keep: state.indexerKeepBuf,
                                keepOffset: dIdx * maxKeyCount,
                                visibleKeys: keyCount,
                                budget: topK,
                                blockRatio: 1
                            )
                        }
                    }
                    try commitAndWait(iCB, label: "nano.multi.idxSelectBatch.\(blockIndex)")
                }

                let scoresBase = maxKeyCount > 0
                    ? UnsafePointer(state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: dcpN * maxKeyCount))
                    : nil
                let keepBase = maxKeyCount > 0
                    ? UnsafePointer(state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: dcpN * maxKeyCount))
                    : nil
                for (dIdx, lane) in dcpLanes.enumerated() {
                    let keyCount = laneKeyCounts[dIdx]
                    let sPtr = (keyCount > 0) ? scoresBase?.advanced(by: dIdx * maxKeyCount) : nil
                    let kPtr = (keyCount > topK) ? keepBase?.advanced(by: dIdx * maxKeyCount) : nil
                    let qPtr = UnsafePointer(fusedBase.advanced(by: lane * 1_668))
                    state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        packSparseStageRecord(
                            keyCount: keyCount,
                            scoresPtr: sPtr,
                            keepPtr: kPtr,
                            localQPtr: qPtr,
                            topK: topK,
                            candCap: candCap,
                            into: base.advanced(by: dIdx * stageRecBytes)
                        )
                    }
                }

                try state.dcpStageSendBuf.withUnsafeBytes { sRaw in
                    try state.dcpStageRecvBuf.withUnsafeMutableBytes { rRaw in
                        guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(
                            local: sBase, output: rBase, chunkBytes: stageChunkBytes, layer: UInt8(clamping: blockIndex))
                    }
                }

                let partRecBytes = NanoSessionState.sparsePartialRecordBytes
                let partChunkBytes = dcpN * partRecBytes

                // Batched single-CB DCP attention for all `dcpN <= 4` lanes: hot-ring rows are
                // copied and cold rows are cached/pread into cumulative per-lane row regions, then
                // every lane's attention runs in one GPU command buffer (no per-lane blocking waits
                // or heap partial copies). Falls back per-lane only if the shared buffer capacity or
                // mixed compression modes prevent batching.
                let baseKVComp = slots[dcpLanes[0]].sparseKVStores[blockIndex]?.compressionMode
                    ?? state.kvCompressionMode
                let baseHalfStride = baseKVComp.encodedHalfRowBytes
                var batchedLanes: [(dIdx: Int, localCount: Int, rowBase: Int)] = []
                batchedLanes.reserveCapacity(dcpN)
                var canBatchLanes = (dcpN <= 4)
                var gatheredRowOffset = 0
                if canBatchLanes {
                    for (dIdx, lane) in dcpLanes.enumerated() {
                        let slot = slots[lane]
                        guard let kvStore = slot.sparseKVStores[blockIndex],
                            kvStore.compressionMode == baseKVComp
                        else {
                            canBatchLanes = false
                            break
                        }
                        let qSlotDst = state.sparseGatheredQBuf.contents()
                            .advanced(by: dIdx * 16 * 256 * 4)
                            .bindMemory(to: Float.self, capacity: 16 * 256)
                        state.dcpStageRecvBuf.withUnsafeBytes { rRaw in
                            guard let rBase = rRaw.baseAddress else { return }
                            unpackSparseStageAndSelectLocalIndices(
                                gatheredBase: rBase,
                                rankStrideBytes: stageChunkBytes,
                                slotOffsetBytes: dIdx * stageRecBytes,
                                topK: topK,
                                candCap: candCap,
                                allQueriesDst: qSlotDst
                            )
                        }
                        let localCount = state.dcpLocalIndices.count
                        if localCount == 0 {
                            batchedLanes.append((dIdx, 0, gatheredRowOffset))
                            continue
                        }
                        if gatheredRowOffset + localCount > 4 * 2_048 {
                            canBatchLanes = false
                            break
                        }
                        let kRaw = state.sparseGatheredKBF16Buf.contents()
                            .advanced(by: gatheredRowOffset * baseHalfStride)
                        let vRaw = state.sparseGatheredVBF16Buf.contents()
                            .advanced(by: gatheredRowOffset * baseHalfStride)
                        let hotCount = try kvStore.gatherEncodedHotRowsAndCollectCold(
                            localIndices: state.dcpLocalIndices,
                            keysRawDestination: kRaw,
                            valuesRawDestination: vRaw,
                            coldIndicesOut: &state.dcpColdIndices
                        )
                        let coldCount = state.dcpColdIndices.count
                        if coldCount > 0 {
                            try kvStore.preadEncodedColdRowsParallel(
                                coldIndices: state.dcpColdIndices,
                                keysRawDestination: kRaw.advanced(by: hotCount * baseHalfStride),
                                valuesRawDestination: vRaw.advanced(by: hotCount * baseHalfStride)
                            )
                        }
                        batchedLanes.append((dIdx, localCount, gatheredRowOffset))
                        gatheredRowOffset += localCount
                    }
                }

                if canBatchLanes && batchedLanes.count == dcpN {
                    let hasNonEmpty = batchedLanes.contains { $0.localCount > 0 }
                    if hasNonEmpty {
                        let dCB = try makeCommandBuffer()
                        guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create batched multi DCP encoder")
                        }
                        for item in batchedLanes where item.localCount > 0 {
                            pipelines.encodeCoalescedSparseAttention(
                                encoder: dEnc,
                                qBuffer: state.sparseGatheredQBuf,
                                qOffset: item.dIdx * 16 * 256 * 4,
                                keysBuffer: state.sparseGatheredKBF16Buf,
                                valuesBuffer: state.sparseGatheredVBF16Buf,
                                kvByteOffset: item.rowBase * baseHalfStride,
                                scoresBuffer: state.sparseAttnScoresBuf,
                                scoresOffset: item.dIdx * 16 * 2_048 * 4,
                                lseBuffer: state.sparseAttnLSEBuf,
                                lseOffset: item.dIdx * 16 * 4,
                                outBuffer: state.ffnMidBuf,
                                outOffset: item.dIdx * 16 * 256 * 4,
                                count: item.localCount,
                                heads: 16,
                                compressionMode: baseKVComp
                            )
                        }
                        dEnc.endEncoding()
                        try commitAndWait(dCB, label: "nano.multi.dcpBatch.\(blockIndex)")
                    }
                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let sendBase = raw.baseAddress else { return }
                        for item in batchedLanes {
                            let dst = sendBase.advanced(by: item.dIdx * partRecBytes)
                            if item.localCount == 0 {
                                memset(dst, 0, 16 * 256 * 4)
                                let negInfBits = (-Float.infinity).bitPattern
                                for h in 0..<16 {
                                    dst.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                                }
                            } else {
                                memcpy(dst, state.ffnMidBuf.contents().advanced(by: item.dIdx * 16 * 256 * 4), 16 * 256 * 4)
                                memcpy(
                                    dst.advanced(by: 16 * 256 * 4),
                                    state.sparseAttnLSEBuf.contents().advanced(by: item.dIdx * 16 * 4),
                                    16 * 4
                                )
                            }
                        }
                    }
                } else {
                    let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                    for (dIdx, lane) in dcpLanes.enumerated() {
                        let slot = slots[lane]
                        guard let kvStore = slot.sparseKVStores[blockIndex] else { continue }
                        state.dcpStageRecvBuf.withUnsafeBytes { rRaw in
                            guard let rBase = rRaw.baseAddress else { return }
                            unpackSparseStageAndSelectLocalIndices(
                                gatheredBase: rBase,
                                rankStrideBytes: stageChunkBytes,
                                slotOffsetBytes: dIdx * stageRecBytes,
                                topK: topK,
                                candCap: candCap,
                                allQueriesDst: qDst
                            )
                        }
                        let localCount = state.dcpLocalIndices.count
                        if localCount == 0 {
                            state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                guard let base = raw.baseAddress?.advanced(by: dIdx * partRecBytes) else { return }
                                memset(base, 0, 16 * 256 * 4)
                                let negInfBits = (-Float.infinity).bitPattern
                                for h in 0..<16 {
                                    base.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                                }
                            }
                        } else {
                            let halfStride = kvStore.encodedHalfRowBytes
                            let kRaw = state.sparseGatheredKBF16Buf.contents()
                            let vRaw = state.sparseGatheredVBF16Buf.contents()
                            let hotCount = try kvStore.gatherEncodedHotRowsAndCollectCold(
                                localIndices: state.dcpLocalIndices,
                                keysRawDestination: kRaw,
                                valuesRawDestination: vRaw,
                                coldIndicesOut: &state.dcpColdIndices
                            )
                            let coldCount = state.dcpColdIndices.count
                            if hotCount > 0 && coldCount > 0 {
                                let hotCB = try makeCommandBuffer()
                                guard let hEnc = context.makeDecodeComputeEncoder(hotCB) else {
                                    throw Mistral5NanoMetalError.commandFailed("cannot create multi DCP hot encoder")
                                }
                                pipelines.encodeCoalescedSparseAttention(
                                    encoder: hEnc,
                                    qBuffer: state.sparseGatheredQBuf,
                                    qOffset: 0,
                                    keysBuffer: state.sparseGatheredKBF16Buf,
                                    valuesBuffer: state.sparseGatheredVBF16Buf,
                                    scoresBuffer: state.sparseAttnScoresBuf,
                                    lseBuffer: state.sparseAttnLSEBuf,
                                    outBuffer: state.sparseAttnColdOutBuf,
                                    outOffset: 0,
                                    count: hotCount,
                                    heads: 16,
                                    compressionMode: kvStore.compressionMode
                                )
                                hEnc.endEncoding()
                                let hotTicket = context.commitAsyncWithTicket(hotCB)
                                do {
                                    try kvStore.preadEncodedColdRowsParallel(
                                        coldIndices: state.dcpColdIndices,
                                        keysRawDestination: kRaw.advanced(by: hotCount * halfStride),
                                        valuesRawDestination: vRaw.advanced(by: hotCount * halfStride)
                                    )
                                } catch {
                                    _ = context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: hotCB)
                                    throw error
                                }
                                guard context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: hotCB) else {
                                    throw Mistral5NanoMetalError.commandFailed("multi DCP hot CB failed")
                                }
                                var hotOutCopy = [Float](repeating: 0, count: 16 * 256)
                                var hotLSECopy = [Float](repeating: 0, count: 16)
                                memcpy(&hotOutCopy, state.sparseAttnColdOutBuf.contents(), 16 * 256 * 4)
                                memcpy(&hotLSECopy, state.sparseAttnLSEBuf.contents(), 16 * 4)

                                let coldCB = try makeCommandBuffer()
                                guard let cEnc = context.makeDecodeComputeEncoder(coldCB) else {
                                    throw Mistral5NanoMetalError.commandFailed("cannot create multi DCP cold encoder")
                                }
                                pipelines.encodeCoalescedSparseAttention(
                                    encoder: cEnc,
                                    qBuffer: state.sparseGatheredQBuf,
                                    qOffset: 0,
                                    keysBuffer: state.sparseGatheredKBF16Buf,
                                    valuesBuffer: state.sparseGatheredVBF16Buf,
                                    kvByteOffset: hotCount * halfStride,
                                    scoresBuffer: state.sparseAttnColdScoresBuf,
                                    lseBuffer: state.sparseAttnColdLSEBuf,
                                    outBuffer: state.sparseAttnColdOutBuf,
                                    outOffset: 0,
                                    count: coldCount,
                                    heads: 16,
                                    compressionMode: kvStore.compressionMode
                                )
                                cEnc.endEncoding()
                                try commitAndWait(coldCB, label: "nano.multi.dcpCold.\(blockIndex).\(lane)")

                                let coldOutPtr = state.sparseAttnColdOutBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                                let coldLSEPtr = state.sparseAttnColdLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                                state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                    guard let dst = raw.baseAddress?.advanced(by: dIdx * partRecBytes) else { return }
                                    hotOutCopy.withUnsafeBufferPointer { hOB in
                                        hotLSECopy.withUnsafeBufferPointer { hLB in
                                            if let ho = hOB.baseAddress, let hl = hLB.baseAddress {
                                                Self.combineTwoLocalSparsePartials(
                                                    hotOut: ho, hotLSE: hl, coldOut: coldOutPtr, coldLSE: coldLSEPtr, into: dst)
                                            }
                                        }
                                    }
                                }
                            } else {
                                if coldCount > 0 {
                                    try kvStore.preadEncodedColdRowsParallel(
                                        coldIndices: state.dcpColdIndices,
                                        keysRawDestination: kRaw,
                                        valuesRawDestination: vRaw
                                    )
                                }
                                let dCB = try makeCommandBuffer()
                                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                                    throw Mistral5NanoMetalError.commandFailed("cannot create multi DCP encoder")
                                }
                                pipelines.encodeCoalescedSparseAttention(
                                    encoder: dEnc,
                                    qBuffer: state.sparseGatheredQBuf,
                                    qOffset: 0,
                                    keysBuffer: state.sparseGatheredKBF16Buf,
                                    valuesBuffer: state.sparseGatheredVBF16Buf,
                                    scoresBuffer: state.sparseAttnScoresBuf,
                                    lseBuffer: state.sparseAttnLSEBuf,
                                    outBuffer: state.sparseAttnColdOutBuf,
                                    outOffset: 0,
                                    count: localCount,
                                    heads: 16,
                                    compressionMode: kvStore.compressionMode
                                )
                                dEnc.endEncoding()
                                try commitAndWait(dCB, label: "nano.multi.dcp.\(blockIndex).\(lane)")

                                state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                    guard let dst = raw.baseAddress?.advanced(by: dIdx * partRecBytes) else { return }
                                    memcpy(dst, state.sparseAttnColdOutBuf.contents(), 16 * 256 * 4)
                                    memcpy(dst.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
                                }
                            }
                        }
                    }
                }

                try state.dcpPartialSendBuf.withUnsafeBytes { sRaw in
                    try state.dcpPartialRecvBuf.withUnsafeMutableBytes { rRaw in
                        guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(
                            local: sBase, output: rBase, chunkBytes: partChunkBytes, layer: UInt8(clamping: blockIndex))
                    }
                }

                let outBase = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: D * 1_024)
                state.dcpPartialRecvBuf.withUnsafeBytes { rRaw in
                    guard let rBase = rRaw.baseAddress else { return }
                    for (dIdx, lane) in dcpLanes.enumerated() {
                        combineGatheredSparsePartialsToLocalSlice(
                            gatheredBase: rBase,
                            rankStrideBytes: partChunkBytes,
                            slotOffsetBytes: dIdx * partRecBytes,
                            roundToBF16: false,
                            into: outBase.advanced(by: lane * 1_024)
                        )
                    }
                }
            } else {
                // Mock-collectives fallback (unit tests):
                for lane in dcpLanes {
                    let slot = slots[lane]
                    guard
                        let kvStore = slot.sparseKVStores[blockIndex],
                        let idxStore = slot.sparseIndexerKeys[blockIndex]
                    else { continue }
                    let keyCount = idxStore.count
                    var cands: [Mistral5NanoIndexerCandidate] = []
                    if keyCount > 0 {
                        try state.ensureIndexerScratchCapacity(device: context.device, keyCount: keyCount, context: context)
                        let iCB = try makeCommandBuffer()
                        guard let iEnc = context.makeDecodeComputeEncoder(iCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create mock multi idxScore encoder")
                        }
                        pipelines.encodeIndexerScores(
                            encoder: iEnc,
                            queryBuffer: state.sparseIdxQueryBuf,
                            queryOffset: lane * 512 * 4,
                            weightsBuffer: state.sparseFusedProjBuf,
                            weightsOffset: (lane * 1_668 + 1_664) * 4,
                            keyStorage: idxStore,
                            keyCount: keyCount,
                            scoresBuffer: state.indexerScoresBuf,
                            scoresOffset: 0
                        )
                        iEnc.endEncoding()
                        try MetalOps.encodeQSAIndexerSelect(context: context, commandBuffer: iCB, scores: state.indexerScoresBuf, keep: state.indexerKeepBuf, visibleKeys: keyCount, budget: min(topK, keyCount), blockRatio: 1)
                        try commitAndWait(iCB, label: "nano.multi.mockIdx.\(blockIndex).\(lane)")
                        let sPtr = state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCount)
                        let kPtr = state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCount)
                        for idx in 0..<keyCount where kPtr[idx] != 0 {
                            cands.append(Mistral5NanoIndexerCandidate(score: sPtr[idx], position: rank + idx * worldSize))
                        }
                    }
                    let localQuery = Array(UnsafeBufferPointer(start: fusedBase.advanced(by: lane * 1_668), count: 1_024))
                    let gathered = try collectives.gatherSparseStage(localCandidates: cands, localQuery: localQuery, topK: topK)
                    let localIndices = Mistral5NanoDCP.localize(gathered.globalTopK, rank: rank, worldSize: worldSize)
                    let partial: Mistral5NanoSparsePartial
                    if localIndices.isEmpty {
                        partial = Mistral5NanoSparsePartial(attended: [Float](repeating: 0, count: 16 * 256), lse: [Float](repeating: -Float.infinity, count: 16))
                    } else {
                        try kvStore.gatherEncodedRows(
                            localIndices: localIndices,
                            keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                            valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                        )
                        gathered.allQueries.withUnsafeBytes { raw in
                            if let base = raw.baseAddress { memcpy(state.sparseGatheredQBuf.contents(), base, 16 * 256 * 4) }
                        }
                        let dCB = try makeCommandBuffer()
                        guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create mock multi DCP encoder")
                        }
                        pipelines.encodeCoalescedSparseAttention(encoder: dEnc, qBuffer: state.sparseGatheredQBuf, qOffset: 0, keysBuffer: state.sparseGatheredKBF16Buf, valuesBuffer: state.sparseGatheredVBF16Buf, scoresBuffer: state.sparseAttnScoresBuf, lseBuffer: state.sparseAttnLSEBuf, outBuffer: state.sparseAttnColdOutBuf, outOffset: 0, count: localIndices.count, heads: 16, compressionMode: kvStore.compressionMode)
                        dEnc.endEncoding()
                        try commitAndWait(dCB, label: "nano.multi.mockDCP.\(blockIndex).\(lane)")
                        let oPtr = state.sparseAttnColdOutBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                        let lPtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                        partial = Mistral5NanoSparsePartial(
                            attended: Array(UnsafeBufferPointer(start: oPtr, count: 16 * 256)),
                            lse: Array(UnsafeBufferPointer(start: lPtr, count: 16))
                        )
                    }
                    let partials = try collectives.allGatherSparsePartials(partial)
                    let combined16 = try Mistral5NanoLSECombine.combine(outputs: partials.map(\.attended), lseValues: partials.map(\.lse), headDim: 256)
                    let dstPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: D * 1_024).advanced(by: lane * 1_024)
                    let localStart = rank * 4 * 256
                    for i in 0..<1_024 { dstPtr[i] = combined16[localStart + i] }
                }
            }
        }

        // 3. Single batched BF16 round + `wo` GEMM across all `D` sessions!
        let woCB = try makeCommandBuffer()
        guard let woEnc = context.makeDecodeComputeEncoder(woCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create multi-slot sparseWO encoder")
        }
        var outTotal = UInt32(D * 1_024)
        woEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        woEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
        woEnc.setBytes(&outTotal, length: 4, index: 1)
        woEnc.dispatchThreadgroups(
            MTLSize(width: (D * 1_024 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        dispatchVerifyBatchBF16(
            encoder: woEnc,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 1_024,
            tokens: D
        )
        woEnc.endEncoding()
        try commitAndWait(woCB, label: "nano.multi.sparseWO.\(blockIndex)")
    }

    private func executeSlotPrefillGDP(
        slot: NanoSessionSlot,
        blockIndex: Int,
        handles: NanoGDPHandles,
        tokens N: Int,
        snapshotAfterTokens: Int?
    ) throws -> (qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])? {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard
            let qConv = slot.gdpQConvStates[blockIndex],
            let kConv = slot.gdpKConvStates[blockIndex],
            let vConv = slot.gdpVConvStates[blockIndex],
            let recState = slot.gdpRecurrentStates[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing GDP state for slot \(slot.slotID) block \(blockIndex)")
        }

        let useBatchedGDPPrefill = ProcessInfo.processInfo.environment["TTDD_NANO_BATCH_GDP_PREFILL"] != "0"

        if let sc = snapshotAfterTokens, sc > 0, sc < N {
            let projCB = try makeCommandBuffer()
            try encodeNanoBF16GEMM(
                commandBuffer: projCB,
                weightsOffset: handles.fusedProjection.offset,
                x: state.mixerNormedBuf,
                y: state.gdpFusedProjBuf,
                rows: 4_632,
                cols: hidden,
                tokenCount: N
            )
            guard let preEnc = context.makeDecodeComputeEncoder(projCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot GDP pre-snap encoder")
            }
            if useBatchedGDPPrefill {
                encodeGDPPrefillBatch(
                    encoder: preEnc,
                    handles: handles,
                    fusedOffset: 0,
                    qConvState: qConv,
                    kConvState: kConv,
                    vConvState: vConv,
                    recurrentState: recState,
                    normedOutOffset: 0,
                    steps: sc
                )
            } else {
                for t in 0..<sc {
                    encodeGDPSequenceStep(
                        encoder: preEnc,
                        handles: handles,
                        fusedBuffer: state.gdpFusedProjBuf,
                        fusedBaseOffset: t * 4_632 * 4,
                        qConvState: qConv,
                        kConvState: kConv,
                        vConvState: vConv,
                        recurrentState: recState,
                        normedOutBuffer: state.gdpNormedBatchBuf,
                        normedOutOffset: t * 384 * 4
                    )
                }
            }
            preEnc.endEncoding()
            try commitAndWait(projCB, label: "nano.slot\(slot.slotID).gdpPre.\(blockIndex)")

            let snap = (
                qConv: Self.copyFloats(qConv, count: qConv.length / 4),
                kConv: Self.copyFloats(kConv, count: kConv.length / 4),
                vConv: Self.copyFloats(vConv, count: vConv.length / 4),
                recurrent: Self.copyFloats(recState, count: recState.length / 4)
            )

            let postCB = try makeCommandBuffer()
            guard let postEnc = context.makeDecodeComputeEncoder(postCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot GDP post-snap encoder")
            }
            if useBatchedGDPPrefill {
                encodeGDPPrefillBatch(
                    encoder: postEnc,
                    handles: handles,
                    fusedOffset: sc * 4_632 * 4,
                    qConvState: qConv,
                    kConvState: kConv,
                    vConvState: vConv,
                    recurrentState: recState,
                    normedOutOffset: sc * 384 * 4,
                    steps: N - sc
                )
            } else {
                for t in sc..<N {
                    encodeGDPSequenceStep(
                        encoder: postEnc,
                        handles: handles,
                        fusedBuffer: state.gdpFusedProjBuf,
                        fusedBaseOffset: t * 4_632 * 4,
                        qConvState: qConv,
                        kConvState: kConv,
                        vConvState: vConv,
                        recurrentState: recState,
                        normedOutBuffer: state.gdpNormedBatchBuf,
                        normedOutOffset: t * 384 * 4
                    )
                }
            }
            postEnc.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: postCB,
                weightsOffset: handles.wo.offset,
                x: state.gdpNormedBatchBuf,
                y: state.blockUpdateBuf,
                rows: hidden,
                cols: 384,
                tokenCount: N
            )
            try commitAndWait(postCB, label: "nano.slot\(slot.slotID).gdpPost.\(blockIndex)")
            return snap
        }

        let cb = try makeCommandBuffer()
        try encodeNanoBF16GEMM(
            commandBuffer: cb,
            weightsOffset: handles.fusedProjection.offset,
            x: state.mixerNormedBuf,
            y: state.gdpFusedProjBuf,
            rows: 4_632,
            cols: hidden,
            tokenCount: N
        )
        guard let seqEnc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create slot GDP scan encoder")
        }
        if useBatchedGDPPrefill {
            encodeGDPPrefillBatch(
                encoder: seqEnc,
                handles: handles,
                fusedOffset: 0,
                qConvState: qConv,
                kConvState: kConv,
                vConvState: vConv,
                recurrentState: recState,
                normedOutOffset: 0,
                steps: N
            )
        } else {
            for t in 0..<N {
                encodeGDPSequenceStep(
                    encoder: seqEnc,
                    handles: handles,
                    fusedBuffer: state.gdpFusedProjBuf,
                    fusedBaseOffset: t * 4_632 * 4,
                    qConvState: qConv,
                    kConvState: kConv,
                    vConvState: vConv,
                    recurrentState: recState,
                    normedOutBuffer: state.gdpNormedBatchBuf,
                    normedOutOffset: t * 384 * 4
                )
            }
        }
        seqEnc.endEncoding()
        try encodeNanoBF16GEMM(
            commandBuffer: cb,
            weightsOffset: handles.wo.offset,
            x: state.gdpNormedBatchBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 384,
            tokenCount: N
        )
        try commitAndWait(cb, label: "nano.slot\(slot.slotID).gdp.\(blockIndex)")
        return nil
    }

    private func executeSlotPrefillSparse(
        slot: NanoSessionSlot,
        blockIndex: Int,
        handles: NanoSparseHandles,
        startPosition: Int,
        tokens N: Int
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = qualityProfile.dsaWindowTokens
        let anyLong = (startPosition + N) > topK
        guard
            let kvStore = slot.sparseKVStores[blockIndex],
            let idxStore = slot.sparseIndexerKeys[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing sparse state for slot \(slot.slotID) block \(blockIndex)")
        }

        let projCB = try makeCommandBuffer()
        try encodeNanoBF16GEMM(
            commandBuffer: projCB,
            weightsOffset: handles.fusedQKVIndexerKW.offset,
            x: state.mixerNormedBuf,
            y: state.sparseFusedProjBuf,
            rows: 1_668,
            cols: hidden,
            tokenCount: N
        )
        guard let pEnc = context.makeDecodeComputeEncoder(projCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill sparse prep encoder")
        }
        var totalProj = UInt32(N * 1_668)
        pEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        pEnc.setBytes(&totalProj, length: 4, index: 1)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (N * 1_668 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var cols512: UInt32 = 512
        var rowsN = UInt32(N)
        var stride1668: UInt32 = 1_668
        pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
        pEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        pEnc.setBytes(&cols512, length: 4, index: 2)
        pEnc.setBytes(&rowsN, length: 4, index: 3)
        pEnc.setBytes(&stride1668, length: 4, index: 4)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var dim128: UInt32 = 128
        var epsLN: Float = 1e-6
        pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
        pEnc.setBuffer(trunk.buffer, offset: handles.kNormWeight.offset, index: 1)
        pEnc.setBuffer(trunk.buffer, offset: handles.kNormBias.offset, index: 2)
        pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
        pEnc.setBytes(&dim128, length: 4, index: 4)
        pEnc.setBytes(&rowsN, length: 4, index: 5)
        pEnc.setBytes(&epsLN, length: 4, index: 6)
        pEnc.setBytes(&stride1668, length: 4, index: 7)
        pEnc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
        pEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
        pEnc.setBytes(&dim128, length: 4, index: 2)
        pEnc.setBytes(&rowsN, length: 4, index: 3)
        pEnc.setBytes(&dim128, length: 4, index: 4)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (N * 128 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )

        if anyLong {
            var dim3072 = UInt32(hidden)
            pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
            pEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
            pEnc.setBuffer(trunk.buffer, offset: handles.qInputNormWeight.offset, index: 1)
            pEnc.setBuffer(trunk.buffer, offset: handles.qInputNormBias.offset, index: 2)
            pEnc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
            pEnc.setBytes(&dim3072, length: 4, index: 4)
            pEnc.setBytes(&rowsN, length: 4, index: 5)
            pEnc.setBytes(&epsLN, length: 4, index: 6)
            pEnc.setBytes(&dim3072, length: 4, index: 7)
            pEnc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            pEnc.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: projCB,
                weightsOffset: handles.indexerWQB.offset,
                x: state.sparseLNOutBuf,
                y: state.sparseIdxQueryBuf,
                rows: 512,
                cols: hidden,
                tokenCount: N
            )
            guard let postQEnc = context.makeDecodeComputeEncoder(projCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill post-wq_b encoder")
            }
            var totalQ = UInt32(N * 512)
            postQEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            postQEnc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
            postQEnc.setBytes(&totalQ, length: 4, index: 1)
            postQEnc.dispatchThreadgroups(
                MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
            var cols4: UInt32 = 4
            postQEnc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
            postQEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
            postQEnc.setBytes(&scaleW, length: 4, index: 1)
            postQEnc.setBytes(&cols4, length: 4, index: 2)
            postQEnc.setBytes(&rowsN, length: 4, index: 3)
            postQEnc.setBytes(&stride1668, length: 4, index: 4)
            postQEnc.dispatchThreadgroups(
                MTLSize(width: (N * 4 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            postQEnc.endEncoding()
        } else {
            pEnc.endEncoding()
        }
        try commitAndWait(projCB, label: "nano.slot\(slot.slotID).sparseProj.\(blockIndex)")

        let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 512)
        let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 128)
        let fusedBase = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: N * 1_668)

        // Pure short-context (`<= 2,048`) single-CB path:
        if !anyLong && kvStore.allVisibleCount == startPosition {
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                try kvStore.appendReplicatedIfWithinLimit(globalPosition: pos, keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
            }
            let aCB = try makeCommandBuffer()
            guard let aEnc = context.makeDecodeComputeEncoder(aCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill allVis encoder")
            }
            for t in 0..<N {
                pipelines.encodeCoalescedSparseAttention(
                    encoder: aEnc,
                    qBuffer: state.sparseFusedProjBuf,
                    qOffset: t * 1_668 * 4,
                    keysBuffer: kvStore.replicatedKeysBuffer,
                    valuesBuffer: kvStore.replicatedValuesBuffer,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.sparseAttnOutBuf,
                    outOffset: t * 1_024 * 4,
                    count: startPosition + t + 1,
                    heads: 4,
                    compressionMode: kvStore.compressionMode
                )
            }
            var outTotal = UInt32(N * 1_024)
            aEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            aEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            aEnc.setBytes(&outTotal, length: 4, index: 1)
            aEnc.dispatchThreadgroups(MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            aEnc.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: aCB,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                y: state.blockUpdateBuf,
                rows: hidden,
                cols: 1_024,
                tokenCount: N
            )
            try commitAndWait(aCB, label: "nano.slot\(slot.slotID).sparseAllVis.\(blockIndex)")
            return
        }

        // Long-context (`> 2,048`) or boundary-straddling DCP chunk:
        if startPosition >= topK, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let maxPossibleKeys = ((startPosition + N + worldSize - 1) / worldSize) + 2
            let candCap = min(topK, max(16, (maxPossibleKeys + 7) & ~7))
            let stageRecBytes = candCap * 8 + 1_024 * 4
            let stageChunkBytes = N * stageRecBytes

            let visPtr = state.indexerVisCountsBuf.contents().bindMemory(to: UInt32.self, capacity: N)
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                visPtr[t] = UInt32(idxStore.count)
            }
            let maxKeyCount = idxStore.count
            let subBatchCap = 16
            let strideKeys = ((max(1, maxKeyCount) + 15) & ~15)
            if maxKeyCount > 0 {
                try state.ensureIndexerScratchCapacity(
                    device: context.device, keyCount: subBatchCap * strideKeys, context: context)
                var baseT = 0
                while baseT < N {
                    let subN = min(subBatchCap, N - baseT)
                    let sCB = try makeCommandBuffer()
                    guard let sEnc = context.makeDecodeComputeEncoder(sCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill batched idxScore encoder")
                    }
                    pipelines.encodeIndexerScoresBatch(
                        encoder: sEnc,
                        queryBuffer: state.sparseIdxQueryBuf,
                        queryOffset: baseT * 512 * 4,
                        fusedProjBuffer: state.sparseFusedProjBuf,
                        fusedProjOffset: baseT * 1_668 * 4,
                        visibleKeyCountsBuffer: state.indexerVisCountsBuf,
                        visibleKeyCountsOffset: baseT * 4,
                        keyStorage: idxStore,
                        scoresBuffer: state.indexerScoresBuf,
                        scoresOffset: 0,
                        maxKeyCount: strideKeys,
                        tokens: subN
                    )
                    sEnc.endEncoding()
                    for subIdx in 0..<subN {
                        let vis = Int(visPtr[baseT + subIdx])
                        if vis > topK {
                            try MetalOps.encodeQSAIndexerSelect(
                                context: context,
                                commandBuffer: sCB,
                                scores: state.indexerScoresBuf,
                                scoresOffset: subIdx * strideKeys * 4,
                                keep: state.indexerKeepBuf,
                                keepOffset: subIdx * strideKeys,
                                visibleKeys: vis,
                                budget: topK,
                                blockRatio: 1
                            )
                        }
                    }
                    try commitAndWait(sCB, label: "nano.slot\(slot.slotID).idxBatch.\(blockIndex).\(baseT)")

                    let scoresBase = state.indexerScoresBuf.contents().bindMemory(
                        to: Float.self, capacity: subN * strideKeys)
                    let keepBase = state.indexerKeepBuf.contents().bindMemory(
                        to: UInt8.self, capacity: subN * strideKeys)
                    state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        for subIdx in 0..<subN {
                            let t = baseT + subIdx
                            let vis = Int(visPtr[t])
                            packSparseStageRecord(
                                keyCount: vis,
                                scoresPtr: scoresBase.advanced(by: subIdx * strideKeys),
                                keepPtr: (vis > topK) ? keepBase.advanced(by: subIdx * strideKeys) : nil,
                                localQPtr: fusedBase.advanced(by: t * 1_668),
                                topK: topK,
                                candCap: candCap,
                                into: base.advanced(by: t * stageRecBytes)
                            )
                        }
                    }
                    baseT += subN
                }
            } else {
                state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    for t in 0..<N {
                        packSparseStageRecord(
                            keyCount: 0,
                            scoresPtr: nil,
                            keepPtr: nil,
                            localQPtr: fusedBase.advanced(by: t * 1_668),
                            topK: topK,
                            candCap: candCap,
                            into: base.advanced(by: t * stageRecBytes)
                        )
                    }
                }
            }
            try state.dcpStageSendBuf.withUnsafeBytes { sRaw in
                try state.dcpStageRecvBuf.withUnsafeMutableBytes { rRaw in
                    if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                        try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: stageChunkBytes, layer: UInt8(clamping: blockIndex))
                    }
                }
            }

            let partRecBytes = NanoSessionState.sparsePartialRecordBytes
            let partChunkBytes = N * partRecBytes
            let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
            for t in 0..<N {
                state.dcpStageRecvBuf.withUnsafeBytes { rRaw in
                    if let rb = rRaw.baseAddress {
                        unpackSparseStageAndSelectLocalIndices(
                            gatheredBase: rb,
                            rankStrideBytes: stageChunkBytes,
                            slotOffsetBytes: t * stageRecBytes,
                            topK: topK,
                            candCap: candCap,
                            allQueriesDst: qDst
                        )
                    }
                }
                let lCount = state.dcpLocalIndices.count
                if lCount == 0 {
                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let dst = raw.baseAddress?.advanced(by: t * partRecBytes) else { return }
                        memset(dst, 0, 16 * 256 * 4)
                        let negInf = (-Float.infinity).bitPattern
                        for h in 0..<16 { dst.storeBytes(of: negInf, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self) }
                    }
                } else {
                    try kvStore.gatherEncodedRows(
                        localIndices: state.dcpLocalIndices,
                        keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                        valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                    )
                    let dCB = try makeCommandBuffer()
                    guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill DCP encoder")
                    }
                    pipelines.encodeCoalescedSparseAttention(encoder: dEnc, qBuffer: state.sparseGatheredQBuf, qOffset: 0, keysBuffer: state.sparseGatheredKBF16Buf, valuesBuffer: state.sparseGatheredVBF16Buf, scoresBuffer: state.sparseAttnScoresBuf, lseBuffer: state.sparseAttnLSEBuf, outBuffer: state.sparseAttnColdOutBuf, outOffset: 0, count: lCount, heads: 16, compressionMode: kvStore.compressionMode)
                    dEnc.endEncoding()
                    try commitAndWait(dCB, label: "nano.slot\(slot.slotID).dcp.\(blockIndex).\(t)")
                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let dst = raw.baseAddress?.advanced(by: t * partRecBytes) else { return }
                        memcpy(dst, state.sparseAttnColdOutBuf.contents(), 16 * 256 * 4)
                        memcpy(dst.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
                    }
                }
            }
            try state.dcpPartialSendBuf.withUnsafeBytes { sRaw in
                try state.dcpPartialRecvBuf.withUnsafeMutableBytes { rRaw in
                    if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                        try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: partChunkBytes, layer: UInt8(clamping: blockIndex))
                    }
                }
            }
            let outBase = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024)
            state.dcpPartialRecvBuf.withUnsafeBytes { rRaw in
                guard let rb = rRaw.baseAddress else { return }
                for t in 0..<N {
                    combineGatheredSparsePartialsToLocalSlice(gatheredBase: rb, rankStrideBytes: partChunkBytes, slotOffsetBytes: t * partRecBytes, roundToBF16: false, into: outBase.advanced(by: t * 1_024))
                }
            }
        } else {
            let maxKeys = idxStore.count + (N / worldSize) + 2
            if anyLong && maxKeys > 0 {
                try state.ensureIndexerScratchCapacity(device: context.device, keyCount: maxKeys, context: context)
            }
            for t in 0..<N {
                let pos = startPosition + t
                let allVis = (pos + 1) <= topK
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                if allVis {
                    try kvStore.appendReplicatedIfWithinLimit(globalPosition: pos, keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                if allVis && kvStore.allVisibleCount == pos + 1 {
                    let aCB = try makeCommandBuffer()
                    guard let aEnc = context.makeDecodeComputeEncoder(aCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot boundary allVis encoder")
                    }
                    pipelines.encodeCoalescedSparseAttention(encoder: aEnc, qBuffer: state.sparseFusedProjBuf, qOffset: t * 1_668 * 4, keysBuffer: kvStore.replicatedKeysBuffer, valuesBuffer: kvStore.replicatedValuesBuffer, scoresBuffer: state.sparseAttnScoresBuf, lseBuffer: state.sparseAttnLSEBuf, outBuffer: state.sparseAttnOutBuf, outOffset: t * 1_024 * 4, count: pos + 1, heads: 4, compressionMode: kvStore.compressionMode)
                    aEnc.endEncoding()
                    try commitAndWait(aCB, label: "nano.slot\(slot.slotID).bAllVis.\(blockIndex).\(t)")
                    continue
                }
                let keyCount = idxStore.count
                var cands: [Mistral5NanoIndexerCandidate] = []
                if !allVis && keyCount > 0 {
                    let sCB = try makeCommandBuffer()
                    guard let sEnc = context.makeDecodeComputeEncoder(sCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot boundary idx encoder")
                    }
                    pipelines.encodeIndexerScores(
                        encoder: sEnc,
                        queryBuffer: state.sparseIdxQueryBuf,
                        queryOffset: t * 512 * 4,
                        weightsBuffer: state.sparseFusedProjBuf,
                        weightsOffset: (t * 1_668 + 1_664) * 4,
                        keyStorage: idxStore,
                        keyCount: keyCount,
                        scoresBuffer: state.indexerScoresBuf,
                        scoresOffset: 0
                    )
                    sEnc.endEncoding()
                    try MetalOps.encodeQSAIndexerSelect(context: context, commandBuffer: sCB, scores: state.indexerScoresBuf, keep: state.indexerKeepBuf, visibleKeys: keyCount, budget: min(topK, keyCount), blockRatio: 1)
                    try commitAndWait(sCB, label: "nano.slot\(slot.slotID).bIdx.\(blockIndex).\(t)")
                    let sPtr = state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCount)
                    let kPtr = state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCount)
                    for idx in 0..<keyCount where kPtr[idx] != 0 {
                        cands.append(Mistral5NanoIndexerCandidate(score: sPtr[idx], position: rank + idx * worldSize))
                    }
                }
                let localQuery = Array(UnsafeBufferPointer(start: fusedBase.advanced(by: t * 1_668), count: 1_024))
                let globalTopK: [Int]
                let allQueries: [Float]
                if allVis {
                    globalTopK = Array(0...pos)
                    allQueries = try collectives.allGatherQueries(localQuery)
                } else {
                    let g = try collectives.gatherSparseStage(localCandidates: cands, localQuery: localQuery, topK: topK)
                    globalTopK = g.globalTopK
                    allQueries = g.allQueries
                }
                let lIndices = Mistral5NanoDCP.localize(globalTopK, rank: rank, worldSize: worldSize)
                let partial: Mistral5NanoSparsePartial
                if lIndices.isEmpty {
                    partial = Mistral5NanoSparsePartial(attended: [Float](repeating: 0, count: 16 * 256), lse: [Float](repeating: -Float.infinity, count: 16))
                } else {
                    try kvStore.gatherEncodedRows(
                        localIndices: lIndices,
                        keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                        valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                    )
                    allQueries.withUnsafeBytes { raw in if let b = raw.baseAddress { memcpy(state.sparseGatheredQBuf.contents(), b, 16 * 256 * 4) } }
                    let dCB = try makeCommandBuffer()
                    guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create slot boundary DCP encoder")
                    }
                    pipelines.encodeCoalescedSparseAttention(encoder: dEnc, qBuffer: state.sparseGatheredQBuf, qOffset: 0, keysBuffer: state.sparseGatheredKBF16Buf, valuesBuffer: state.sparseGatheredVBF16Buf, scoresBuffer: state.sparseAttnScoresBuf, lseBuffer: state.sparseAttnLSEBuf, outBuffer: state.sparseAttnColdOutBuf, outOffset: 0, count: lIndices.count, heads: 16, compressionMode: kvStore.compressionMode)
                    dEnc.endEncoding()
                    try commitAndWait(dCB, label: "nano.slot\(slot.slotID).bDCP.\(blockIndex).\(t)")
                    let oPtr = state.sparseAttnColdOutBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                    let lPtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                    partial = Mistral5NanoSparsePartial(
                        attended: Array(UnsafeBufferPointer(start: oPtr, count: 16 * 256)),
                        lse: Array(UnsafeBufferPointer(start: lPtr, count: 16))
                    )
                }
                let partials = try collectives.allGatherSparsePartials(partial)
                let combined16 = try Mistral5NanoLSECombine.combine(outputs: partials.map(\.attended), lseValues: partials.map(\.lse), headDim: 256)
                let dstPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024).advanced(by: t * 1_024)
                let localStart = rank * 4 * 256
                for i in 0..<1_024 { dstPtr[i] = combined16[localStart + i] }
            }
        }

        let woCB = try makeCommandBuffer()
        guard let rEnc = context.makeDecodeComputeEncoder(woCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create slot prefill wo round encoder")
        }
        var outTotal = UInt32(N * 1_024)
        rEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        rEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
        rEnc.setBytes(&outTotal, length: 4, index: 1)
        rEnc.dispatchThreadgroups(MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        rEnc.endEncoding()
        try encodeNanoBF16GEMM(
            commandBuffer: woCB,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 1_024,
            tokenCount: N
        )
        try commitAndWait(woCB, label: "nano.slot\(slot.slotID).sparseWO.\(blockIndex)")
    }

    private func nextSlotTokenMaskWords(slot: NanoSessionSlot) throws -> [UInt32] {
        guard slot.constraintActive else { return [] }
        guard let ringColl = collectives as? Mistral5NanoRingCollectives else {
            throw Mistral5NanoMetalError.invalidBuffer("slot token masking requires ring collectives")
        }
        let vocabularySize = trunk.topLevel.lmHeadLocalRows * worldSize
        let wordCount = (vocabularySize + 31) / 32
        let maskBytes = wordCount * 4
        if tokenMaskLocalBuf.count != maskBytes {
            tokenMaskLocalBuf = [UInt8](repeating: 0, count: maskBytes)
            tokenMaskRecvBuf = []
            tokenMaskWords = [UInt32](repeating: 0, count: wordCount)
        }
        tokenMaskLocalBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base, 0, maskBytes)
            guard rank == 0, let source = slot.tokenMaskSource else { return }
            let words = source.nextTokenMask()
            guard words.count == wordCount else { return }
            words.withUnsafeBufferPointer { src in
                if let srcBase = src.baseAddress {
                    memcpy(base, srcBase, maskBytes)
                }
            }
        }
        try tokenMaskLocalBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            try ringColl.broadcastRaw(buffer: base, byteCount: maskBytes, layer: 0xFB)
        }
        tokenMaskLocalBuf.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            tokenMaskWords.withUnsafeMutableBytes { dst in
                if let dstBase = dst.baseAddress {
                    memcpy(dstBase, base, maskBytes)
                }
            }
        }
        return tokenMaskWords
    }

    private func sampleSingleSlotFromLocalLogits(
        slot: NanoSessionSlot,
        localPtr: UnsafePointer<Float>,
        sampling: Mistral5NanoServeSampling,
        cancelSlot: Bool
    ) throws -> Int? {
        let res = try sampleSingleSlotFromLocalLogitsWithContinuation(
            slot: slot,
            localPtr: localPtr,
            sampling: sampling,
            cancelSlot: cancelSlot,
            localContinuation: nil
        )
        return res.token
    }

    private func sampleSingleSlotFromLocalLogitsWithContinuation(
        slot: NanoSessionSlot,
        localPtr: UnsafePointer<Float>,
        sampling: Mistral5NanoServeSampling,
        cancelSlot: Bool,
        localContinuation: Mistral5NanoServeControl.NextStepContinuation?
    ) throws -> (token: Int?, continuation: Mistral5NanoServeControl.NextStepContinuation) {
        slot.lastTokenLogprob = nil
        slot.lastTopLogprobs.removeAll(keepingCapacity: true)
        let localCount = trunk.topLevel.lmHeadLocalRows
        let localCancel = (rank == 0 && cancelSlot)
        let attachTrailer = (localContinuation != nil)

        if let ringColl = collectives as? Mistral5NanoRingCollectives,
            !slot.constraintActive,
            !sampling.captureLogprobs
        {
            if sampling.temperature == 0 {
                var bestVal = -Float.infinity
                var bestIdx = 0
                for i in 0..<localCount {
                    let v = localPtr[i].isNaN ? -Float.infinity : localPtr[i]
                    if v > bestVal { bestVal = v; bestIdx = i }
                }
                let encIdx = UInt32(bestIdx) | (localCancel ? Self.cancelWireBit : 0)
                let wordsPerRank = attachTrailer ? 4 : 2
                var sendWords = [UInt32](repeating: 0, count: wordsPerRank)
                sendWords[0] = bestVal.bitPattern
                sendWords[1] = encIdx
                if attachTrailer, rank == 0, let cont = localContinuation {
                    sendWords[2] = cont.magic
                    sendWords[3] = cont.packedWord1
                }
                var gathered = [UInt32](repeating: 0, count: worldSize * wordsPerRank)
                try sendWords.withUnsafeBytes { sRaw in
                    try gathered.withUnsafeMutableBytes { rRaw in
                        if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                            try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: wordsPerRank * 4, layer: 0xFE)
                        }
                    }
                }
                let rxCont: Mistral5NanoServeControl.NextStepContinuation = attachTrailer
                    ? .fromWords(gathered[2], gathered[3])
                    : .none
                if (gathered[1] & Self.cancelWireBit) != 0 {
                    return (nil, rxCont)
                }
                var gBest = -Float.infinity
                var gID = Int.max
                for r in 0..<worldSize {
                    let baseOff = r * wordsPerRank
                    let val = Float(bitPattern: gathered[baseOff])
                    let gid = r * localCount + Int(gathered[baseOff + 1] & ~Self.cancelWireBit)
                    if val > gBest || (val == gBest && gid < gID) { gBest = val; gID = gid }
                }
                guard gBest.isFinite else {
                    throw Mistral5NanoMetalError.invalidBuffer("slot argmax found no finite logits")
                }
                return (gID, rxCont)
            }

            if sampling.temperature > 0, sampling.topK == nil, sampling.topP == 1, sampling.minP > 0 {
                let recBytes = NanoSessionState.minPRecordBytes
                let chunkBytes = recBytes + (attachTrailer ? Mistral5NanoServeControl.NextStepContinuation.byteCount : 0)
                let logMinP = log(Double(sampling.minP))
                var localMax = -Float.infinity
                for i in 0..<localCount {
                    let v = localPtr[i]
                    if v.isFinite && v > localMax { localMax = v }
                }
                let cutoff = localMax.isFinite ? (Double(localMax) + Double(sampling.temperature) * logMinP - 1e-4) : Double.infinity
                var candCount: UInt32 = 0
                state.minPSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    base.storeBytes(of: localMax.bitPattern, toByteOffset: 4, as: UInt32.self)
                    if localMax.isFinite {
                        let gBase = rank * localCount
                        for i in 0..<localCount {
                            let v = localPtr[i]
                            guard v.isFinite, Double(v) >= cutoff else { continue }
                            if candCount < 255 {
                                let off = 8 + Int(candCount) * 8
                                base.storeBytes(of: Int32(gBase + i), toByteOffset: off, as: Int32.self)
                                base.storeBytes(of: v.bitPattern, toByteOffset: off + 4, as: UInt32.self)
                            }
                            candCount += 1
                            if candCount > 255 { break }
                        }
                    }
                    base.storeBytes(of: candCount | (localCancel ? Self.cancelWireBit : 0), toByteOffset: 0, as: UInt32.self)
                    if attachTrailer {
                        let cont = (rank == 0) ? (localContinuation ?? .none) : .none
                        cont.store(to: base, byteOffset: recBytes)
                    }
                }
                try state.minPSendBuf.withUnsafeBytes { sRaw in
                    try state.minPRecvBuf.withUnsafeMutableBytes { rRaw in
                        if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                            try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: chunkBytes, layer: 0xFE)
                        }
                    }
                }
                let fastRes = try state.minPRecvBuf.withUnsafeBytes {
                    raw -> (cancelled: Bool, token: Int?, continuation: Mistral5NanoServeControl.NextStepContinuation) in
                    guard let base = raw.baseAddress else { return (false, nil, .none) }
                    let rxCont: Mistral5NanoServeControl.NextStepContinuation = attachTrailer
                        ? .load(from: base, byteOffset: recBytes)
                        : .none
                    if (base.loadUnaligned(fromByteOffset: 0, as: UInt32.self) & Self.cancelWireBit) != 0 {
                        return (true, nil, rxCont)
                    }
                    var gMax = -Float.infinity
                    for r in 0..<worldSize {
                        let rOff = r * chunkBytes
                        let rCount = base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit
                        if rCount > 255 { return (false, nil, .none) }
                        let rm = Float(bitPattern: base.loadUnaligned(fromByteOffset: rOff + 4, as: UInt32.self))
                        if rm.isFinite && rm > gMax { gMax = rm }
                    }
                    guard gMax.isFinite else {
                        throw Mistral5NanoMetalError.invalidBuffer("slot min_p found no finite logits")
                    }
                    let gCut = Double(gMax) + Double(sampling.temperature) * logMinP - 1e-4
                    let thresh = Float(sampling.minP)
                    var keptIDs: [Int] = []
                    var keptWts: [Float] = []
                    var total: Double = 0
                    for r in 0..<worldSize {
                        let rOff = r * chunkBytes
                        let rCount = Int(base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit)
                        for c in 0..<rCount {
                            let cOff = rOff + 8 + c * 8
                            let gid = Int(base.loadUnaligned(fromByteOffset: cOff, as: Int32.self))
                            let val = Float(bitPattern: base.loadUnaligned(fromByteOffset: cOff + 4, as: UInt32.self))
                            guard val.isFinite, Double(val) >= gCut else { continue }
                            let w = Float(exp(Double((val - gMax) / sampling.temperature)))
                            guard w >= thresh else { continue }
                            keptIDs.append(gid)
                            keptWts.append(w)
                            total += Double(w)
                        }
                    }
                    guard total.isFinite, total > 0 else {
                        throw Mistral5NanoMetalError.invalidBuffer("slot min_p invalid probability total")
                    }
                    var rng = NanoSplitMix64(seed: sampling.seed)
                    var target = rng.nextUnit() * total
                    for (pos, id) in keptIDs.enumerated() {
                        target -= Double(keptWts[pos])
                        if target <= 0 { return (false, id, rxCont) }
                    }
                    return (false, keptIDs[keptIDs.count - 1], rxCont)
                }
                if fastRes.cancelled { return (nil, fastRes.continuation) }
                if let tok = fastRes.token { return (tok, fastRes.continuation) }
            }
        }

        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            var cancelWord: UInt32 = localCancel ? 1 : 0
            var gatheredCancel = [UInt32](repeating: 0, count: worldSize)
            try withUnsafeBytes(of: &cancelWord) { sRaw in
                try gatheredCancel.withUnsafeMutableBytes { rRaw in
                    if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                        try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: 4, layer: 0xFC)
                    }
                }
            }
            if gatheredCancel[0] != 0 { return (nil, .none) }
        } else if cancelSlot {
            return (nil, .none)
        }

        let localSlice = Array(UnsafeBufferPointer(start: localPtr, count: localCount))
        if !slot.constraintActive, !sampling.captureLogprobs, sampling.temperature == 0 {
            return (try collectives.globalArgmax(localLogits: localSlice), .none)
        }
        var logits = try collectives.allGatherLogits(localSlice)
        if slot.constraintActive {
            let words = try nextSlotTokenMaskWords(slot: slot)
            Mistral5NanoSampler.applyMask(words, to: &logits)
        }
        let tok: Int
        if sampling.temperature == 0 {
            tok = try Mistral5NanoSampler.greedy(logits: logits)
        } else {
            tok = try Mistral5NanoSampler.sample(
                logits: logits,
                temperature: sampling.temperature,
                topK: sampling.topK,
                topP: sampling.topP,
                minP: sampling.minP,
                seed: sampling.seed
            )
        }
        if slot.constraintActive, rank == 0, let source = slot.tokenMaskSource {
            source.acceptToken(tok)
        }
        if sampling.captureLogprobs, rank == 0,
            let info = Mistral5NanoSampler.logprobs(logits: logits, for: tok, topK: sampling.topLogprobs)
        {
            slot.lastTokenLogprob = info.logprob
            slot.lastTopLogprobs = info.top
        }
        return (tok, .none)
    }

    private func sampleMultiSlotBatch(
        slots: [NanoSessionSlot],
        stepIndices: [Int],
        cancelMask: UInt8,
        localContinuation: Mistral5NanoServeControl.NextStepContinuation? = nil
    ) throws -> (tokens: [Int?], continuation: Mistral5NanoServeControl.NextStepContinuation) {
        let D = slots.count
        let localCount = trunk.topLevel.lmHeadLocalRows
        let attachTrailer = (localContinuation != nil)
        let anySpecial = slots.contains {
            $0.constraintActive || $0.baseSampling.captureLogprobs
                || ($0.baseSampling.temperature > 0 && ($0.baseSampling.topK != nil || $0.baseSampling.topP != 1 || $0.baseSampling.minP <= 0))
        }

        if !anySpecial, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let allGreedy = slots.allSatisfy { $0.baseSampling.temperature == 0 }
            if allGreedy {
                let wordsPerRank = D * 2 + (attachTrailer ? 2 : 0)
                var sendPairs = [UInt32](repeating: 0, count: wordsPerRank)
                for (lane, slot) in slots.enumerated() {
                    let lPtr = verifyLocalLogitsPointer(slot: lane)
                    var bestVal = -Float.infinity
                    var bestIdx = 0
                    for i in 0..<localCount {
                        let v = lPtr[i].isNaN ? -Float.infinity : lPtr[i]
                        if v > bestVal { bestVal = v; bestIdx = i }
                    }
                    let slotCancelled = (rank == 0) && ((cancelMask & (1 << slot.slotID)) != 0)
                    sendPairs[lane * 2] = bestVal.bitPattern
                    sendPairs[lane * 2 + 1] = UInt32(bestIdx) | (slotCancelled ? Self.cancelWireBit : 0)
                }
                if attachTrailer, rank == 0, let cont = localContinuation {
                    sendPairs[D * 2] = cont.magic
                    sendPairs[D * 2 + 1] = cont.packedWord1
                }
                var gathered = [UInt32](repeating: 0, count: worldSize * wordsPerRank)
                try sendPairs.withUnsafeBytes { sRaw in
                    try gathered.withUnsafeMutableBytes { rRaw in
                        if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                            try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: wordsPerRank * 4, layer: 0xFE)
                        }
                    }
                }
                let rxCont: Mistral5NanoServeControl.NextStepContinuation = attachTrailer
                    ? .fromWords(gathered[D * 2], gathered[D * 2 + 1])
                    : .none
                var out = [Int?](repeating: nil, count: D)
                for lane in 0..<D {
                    if (gathered[lane * 2 + 1] & Self.cancelWireBit) != 0 {
                        out[lane] = nil
                        continue
                    }
                    var gBest = -Float.infinity
                    var gID = Int.max
                    for r in 0..<worldSize {
                        let off = r * wordsPerRank + lane * 2
                        let val = Float(bitPattern: gathered[off])
                        let gid = r * localCount + Int(gathered[off + 1] & ~Self.cancelWireBit)
                        if val > gBest || (val == gBest && gid < gID) { gBest = val; gID = gid }
                    }
                    guard gBest.isFinite else {
                        throw Mistral5NanoMetalError.invalidBuffer("multi-slot argmax found no finite logits")
                    }
                    out[lane] = gID
                }
                return (out, rxCont)
            }

            let allMinP = slots.allSatisfy {
                $0.baseSampling.temperature > 0 && $0.baseSampling.topK == nil
                    && $0.baseSampling.topP == 1 && $0.baseSampling.minP > 0
            }
            if allMinP {
                let recBytes = NanoSessionState.minPRecordBytes
                let rankChunkBytes = D * recBytes + (attachTrailer ? Mistral5NanoServeControl.NextStepContinuation.byteCount : 0)
                state.verifyMinPSendBuf.withUnsafeMutableBytes { raw in
                    guard let sendBase = raw.baseAddress else { return }
                    for (lane, slot) in slots.enumerated() {
                        let s = slot.baseSampling
                        let logMinP = log(Double(s.minP))
                        let lPtr = verifyLocalLogitsPointer(slot: lane)
                        let dst = sendBase.advanced(by: lane * recBytes)
                        var localMax = -Float.infinity
                        for i in 0..<localCount {
                            let v = lPtr[i]
                            if v.isFinite && v > localMax { localMax = v }
                        }
                        let cutoff = localMax.isFinite ? (Double(localMax) + Double(s.temperature) * logMinP - 1e-4) : Double.infinity
                        var candCount: UInt32 = 0
                        dst.storeBytes(of: localMax.bitPattern, toByteOffset: 4, as: UInt32.self)
                        if localMax.isFinite {
                            let gBase = rank * localCount
                            for i in 0..<localCount {
                                let v = lPtr[i]
                                guard v.isFinite, Double(v) >= cutoff else { continue }
                                if candCount < 255 {
                                    let off = 8 + Int(candCount) * 8
                                    dst.storeBytes(of: Int32(gBase + i), toByteOffset: off, as: Int32.self)
                                    dst.storeBytes(of: v.bitPattern, toByteOffset: off + 4, as: UInt32.self)
                                }
                                candCount += 1
                                if candCount > 255 { break }
                            }
                        }
                        let slotCancelled = (rank == 0) && ((cancelMask & (1 << slot.slotID)) != 0)
                        dst.storeBytes(of: candCount | (slotCancelled ? Self.cancelWireBit : 0), toByteOffset: 0, as: UInt32.self)
                    }
                    if attachTrailer {
                        let cont = (rank == 0) ? (localContinuation ?? .none) : .none
                        cont.store(to: sendBase, byteOffset: D * recBytes)
                    }
                }
                try state.verifyMinPSendBuf.withUnsafeBytes { sRaw in
                    try state.verifyMinPRecvBuf.withUnsafeMutableBytes { rRaw in
                        if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                            try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: rankChunkBytes, layer: 0xFE)
                        }
                    }
                }
                let fastOut = try state.verifyMinPRecvBuf.withUnsafeBytes {
                    raw -> (tokens: [Int?], continuation: Mistral5NanoServeControl.NextStepContinuation)? in
                    guard let base = raw.baseAddress else { return nil }
                    let rxCont: Mistral5NanoServeControl.NextStepContinuation = attachTrailer
                        ? .load(from: base, byteOffset: D * recBytes)
                        : .none
                    var results = [Int?](repeating: nil, count: D)
                    for (lane, slot) in slots.enumerated() {
                        if (base.loadUnaligned(fromByteOffset: lane * recBytes, as: UInt32.self) & Self.cancelWireBit) != 0 {
                            results[lane] = nil
                            continue
                        }
                        let s = slot.baseSampling
                        let logMinP = log(Double(s.minP))
                        let thresh = Float(s.minP)
                        var gMax = -Float.infinity
                        for r in 0..<worldSize {
                            let rOff = r * rankChunkBytes + lane * recBytes
                            let rCount = base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit
                            if rCount > 255 { return nil }
                            let rm = Float(bitPattern: base.loadUnaligned(fromByteOffset: rOff + 4, as: UInt32.self))
                            if rm.isFinite && rm > gMax { gMax = rm }
                        }
                        guard gMax.isFinite else {
                            throw Mistral5NanoMetalError.invalidBuffer("multi-slot min_p found no finite logits")
                        }
                        let gCut = Double(gMax) + Double(s.temperature) * logMinP - 1e-4
                        var keptIDs: [Int] = []
                        var keptWts: [Float] = []
                        var total: Double = 0
                        for r in 0..<worldSize {
                            let rOff = r * rankChunkBytes + lane * recBytes
                            let rCount = Int(base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit)
                            for c in 0..<rCount {
                                let cOff = rOff + 8 + c * 8
                                let gid = Int(base.loadUnaligned(fromByteOffset: cOff, as: Int32.self))
                                let val = Float(bitPattern: base.loadUnaligned(fromByteOffset: cOff + 4, as: UInt32.self))
                                guard val.isFinite, Double(val) >= gCut else { continue }
                                let w = Float(exp(Double((val - gMax) / s.temperature)))
                                guard w >= thresh else { continue }
                                keptIDs.append(gid)
                                keptWts.append(w)
                                total += Double(w)
                            }
                        }
                        guard total.isFinite, total > 0 else {
                            throw Mistral5NanoMetalError.invalidBuffer("multi-slot min_p invalid probability total")
                        }
                        var rng = NanoSplitMix64(seed: s.seed &+ UInt64(stepIndices[lane]))
                        var target = rng.nextUnit() * total
                        var chosen = keptIDs[keptIDs.count - 1]
                        for (pos, id) in keptIDs.enumerated() {
                            target -= Double(keptWts[pos])
                            if target <= 0 { chosen = id; break }
                        }
                        results[lane] = chosen
                    }
                    return (results, rxCont)
                }
                if let fastOut { return fastOut }
            }
        }

        // Per-lane fallback (mock collectives or constrained/logprob lane):
        var results = [Int?](repeating: nil, count: D)
        for (lane, slot) in slots.enumerated() {
            let stepSampling = Mistral5NanoServeSampling(
                temperature: slot.baseSampling.temperature,
                topK: slot.baseSampling.topK,
                topP: slot.baseSampling.topP,
                minP: slot.baseSampling.minP,
                seed: slot.baseSampling.seed &+ UInt64(stepIndices[lane]),
                captureLogprobs: slot.baseSampling.captureLogprobs,
                topLogprobs: slot.baseSampling.topLogprobs
            )
            results[lane] = try sampleSingleSlotFromLocalLogits(
                slot: slot,
                localPtr: verifyLocalLogitsPointer(slot: lane),
                sampling: stepSampling,
                cancelSlot: (cancelMask & (1 << slot.slotID)) != 0
            )
        }
        return (results, .none)
    }
}
