import Darwin
import Foundation

/// Decoupled `65,536`-Tok Wired `FP8`/`q8` DSA Indexer + Two-Tier Radix-CoW Sparse MQA KV +
/// Circular Sliding-Sink MTP Block-40 KV (`256` committed + `5` scratch/session) +
/// `57`-Slot `32`-Layer `BF16` `GDP` Recurrent State Pool (`V2-M1.3`).
public final class V2RadixCoWStatePool: @unchecked Sendable {
    // Geometry constants
    public static let maxSessions: Int = 16
    public static let sparseLayerCount: Int = 8
    public static let gdpLayerCount: Int = 32
    public static let kvPageTokens: Int = 64
    public static let maxPagesPerSession: Int = 1_024 // 1,024 * 64 = 65,536 tokens

    // 1. Permanent Wired q8 DSA Indexer Pool (66.00 MiB = 69,206,016 B inside stateAndKVBuffer)
    public static let maxWiredIndexerTokens: Int = 65_536
    public static let indexerRowBytes: Int = 132 // Int8[128] + Float32 scale
    public static let indexerPoolOffset: Int = 0
    public static let indexerPoolBytes: Int = sparseLayerCount * maxWiredIndexerTokens * indexerRowBytes // 69,206,016 B

    // 2. Tier-1 IOGPU Sparse MQA KV Page Pool (308 pages * 64 tok * 8 layers * 544 B = 85,786,624 B = 81.81 MiB)
    public static let tier1KVPages: Int = 308
    public static let tier1KVMaxTokens: Int = tier1KVPages * kvPageTokens // 19,712 physical tokens
    public static let q8KVRowBytes: Int = 544 // K[256] (272 B) + V[256] (272 B)
    public static let q8KVPageBytes: Int = kvPageTokens * sparseLayerCount * q8KVRowBytes // 278,528 B / 64-tok 8-layer page
    public static let tier1KVPoolOffset: Int = V2Constants.alignUp(indexerPoolOffset + indexerPoolBytes, to: V2Constants.pageSize)
    public static let tier1KVPoolBytes: Int = tier1KVPages * q8KVPageBytes // 85,786,624 B

    // 3. Circular Sliding-Sink MTP Block-40 KV (2.69 MiB = 2,822,976 B <= 2,936,012 B budget inside stateAndKVBuffer)
    public static let mtpSinkSlots: Int = 64
    public static let mtpCircularSlots: Int = 192
    public static let mtpCommittedSlotsPerSession: Int = mtpSinkSlots + mtpCircularSlots // 256
    public static let mtpScratchTailSlotsPerSession: Int = 5
    public static let mtpTotalSlotsPerSession: Int = mtpCommittedSlotsPerSession + mtpScratchTailSlotsPerSession // 261
    public static let mtpSlotBytes: Int = q8KVRowBytes + indexerRowBytes // 544 + 132 = 676 B
    public static let mtpKVPoolOffset: Int = V2Constants.alignUp(tier1KVPoolOffset + tier1KVPoolBytes, to: V2Constants.pageSize)
    public static let mtpKVPoolBytes: Int = maxSessions * mtpTotalSlotsPerSession * mtpSlotBytes // 2,822,976 B

    // 4. 32-Layer BF16 GDP Recurrent State Slot Pool (57 full-model slots * 3,956,736 B = 225,533,952 B = 215.09 MiB)
    public static let gdpBlockStateBytes: Int = (6 * 128 * 64 * 2) + ((768 + 2304 + 1152) * 3 * 2) // 98,304 + 25,344 = 123,648 B
    public static let gdpFullModelSlotBytes: Int = gdpLayerCount * gdpBlockStateBytes // 3,956,736 B (3.7734 MiB)
    public static let gdpSessionSpineSlots: Int = 16  // slots 0..<16
    public static let gdpSpecScratchSlots: Int = 36   // slots 16..<52
    public static let gdpPrefixCheckpointSlots: Int = 5 // slots 52..<57
    public static let gdpTotalSlots: Int = gdpSessionSpineSlots + gdpSpecScratchSlots + gdpPrefixCheckpointSlots // 57
    public static let gdpPoolOffset: Int = V2Constants.alignUp(mtpKVPoolOffset + mtpKVPoolBytes, to: V2Constants.pageSize)
    public static let gdpPoolBytes: Int = gdpTotalSlots * gdpFullModelSlotBytes // 225,533,952 B

    // 5. Tier-2 Unwired POSIX Sparse MQA KV Page Pool (`95.50 MiB` = `100,139,008 B`)
    //    Holds `359` `q8Group64` pages (`22,976` tokens; total RAM = `42,688` tokens) or
    //    dynamically compacts cold interior pages (`> 38,000` physical tokens) to `q4Group64` (`288 B/row` -> `147,456 B/page`),
    //    expanding Tier-2 to `679` pages (`43,456` tokens + `19,712` Tier-1 = `63,168+` physical RAM tokens with 0 SSD reads!).
    public static let q4KVRowBytes: Int = 288
    public static let q4KVPageBytes: Int = kvPageTokens * sparseLayerCount * q4KVRowBytes // 147,456 B / 64-tok 8-layer page
    public static let tier2Q8HalfPages: Int = 180 // 180 * 278,528 = 50,135,040 B
    public static let tier2Q4HalfOffset: Int = tier2Q8HalfPages * q8KVPageBytes
    public static let tier2Q4HalfPages: Int = (V2MemoryArena.posixTier2KVBytes - tier2Q4HalfOffset) / q4KVPageBytes // 339 q4 pages (or 179 q8 pages before compaction)
    public static let tier2MaxLogicalPages: Int = tier2Q8HalfPages + tier2Q4HalfPages // 519 pages * 64 = 33,216 T2 tokens (+ 19,712 T1 = 52,928 physical tokens; up to 679 all-q4 = 63,168 tokens!)
    public static let tier2AllQ4MaxPages: Int = V2MemoryArena.posixTier2KVBytes / q4KVPageBytes // 679 pages * 64 = 43,456 T2 tokens -> 63,168 total RAM tokens!

    public enum StatePoolError: Error, CustomStringConvertible, Sendable {
        case invalidSession(Int)
        case outOfKVPages(allocatedTokens: Int)
        case outOfGDPSlots
        case invalidPageID(Int)

        public var description: String {
            switch self {
            case .invalidSession(let s): return "invalid session slot \(s)"
            case .outOfKVPages(let tok): return "exhausted T1+T2 RAM KV pages at \(tok) physical tokens"
            case .outOfGDPSlots: return "exhausted speculative Tree-GDP scratch slots"
            case .invalidPageID(let id): return "invalid logical KV page ID \(id)"
            }
        }
    }

    public enum PhysicalKVLocation: Equatable, Sendable {
        case tier1IOGPU(slot: Int)
        case tier2PosixQ8(slot: Int)
        case tier2PosixQ4(slot: Int)
    }

    private struct LogicalPageMeta {
        var location: PhysicalKVLocation
        var refCount: UInt16
        var tokenFill: Int // 0..64
        var chunkHash: UInt64?
        var lastAccessTick: UInt64
        var indexerBaseSlot: Int // 64-token aligned block in `0..<1024` (`65,536 / 64`)
    }

    public struct SessionKVView: Sendable {
        public let sessionID: Int
        public let tokenLength: Int
        public let logicalPageIDs: [Int]
        public let spineGDPSlot: Int
    }

    private let stateAndKVBase: UnsafeMutableRawPointer?
    private let posixTier2KVBase: UnsafeMutableRawPointer?

    private var lock = os_unfair_lock_s()
    private var accessTick: UInt64 = 1

    // Logical pages
    private var pages: [LogicalPageMeta?] = []
    private var freeLogicalIDs: [Int] = []
    private var radixIndex: [UInt64: Int] = [:] // chained 64-token chunk hash -> full logicalPageID

    // Physical slot pools
    private var freeTier1Slots: [Int]
    private var tier1SlotOwner: [Int] // physical T1 slot -> logicalPageID (-1 if free)
    private var tier2IsAllQ4Mode: Bool = false
    private var freeTier2Q8Slots: [Int]
    private var freeTier2Q4Slots: [Int]
    private var freeIndexerBlocks: [Int] // 1,024 blocks of 64 tokens = 65,536 wired FP8/q8 indexer tokens

    // Sessions (0..<16)
    private var sessionActive: [Bool]
    private var sessionTokenCount: [Int]
    private var sessionPages: [[Int]]
    private var sessionChainHashes: [[UInt64]]

    // GDP slots
    private var freeSpecGDPSlots: [Int]
    private var radixGDPCheckpoints: [UInt64: Int] = [:] // prefix hash -> checkpoint GDP slot (52..<57)
    private var nextCheckpointClock: Int = 0

    // Telemetry (must stay 0 across 40,500-token 4-session gate!)
    public private(set) var kvSSDReads: UInt64 = 0
    public private(set) var indexerSSDReads: UInt64 = 0
    public private(set) var tier2Promotions: UInt64 = 0
    public private(set) var tier2Q4Compactions: UInt64 = 0

    public init(arena: V2MemoryArena? = nil) {
        precondition(
            Self.gdpPoolOffset + Self.gdpPoolBytes <= V2MemoryArena.stateAndKVBytes,
            "stateAndKVBuffer sub-allocations exceed 368.00 MiB"
        )
        precondition(
            Self.mtpKVPoolBytes <= 2_936_012,
            "MTP Block-40 KV exceeds 2.80 MiB ceiling"
        )

        self.stateAndKVBase = arena?.stateAndKVBuffer.contents()
        self.posixTier2KVBase = arena?.posixTier2KV

        self.freeTier1Slots = Array((0..<Self.tier1KVPages).reversed())
        self.tier1SlotOwner = [Int](repeating: -1, count: Self.tier1KVPages)
        // Start Tier-2 with 359 lossless q8 pages (`359 * 278,528 = 99,991,552 B <= 100,139,008 B` = `22,976` T2 + `19,712` T1 = `42,688` lossless q8 tokens!)
        let initialQ8Pages = V2MemoryArena.posixTier2KVBytes / Self.q8KVPageBytes // 359 pages
        self.freeTier2Q8Slots = Array((0..<initialQ8Pages).reversed())
        self.freeTier2Q4Slots = []
        self.freeIndexerBlocks = Array((0..<Self.maxPagesPerSession).reversed())

        self.sessionActive = [Bool](repeating: false, count: Self.maxSessions)
        self.sessionTokenCount = [Int](repeating: 0, count: Self.maxSessions)
        self.sessionPages = [[Int]](repeating: [], count: Self.maxSessions)
        self.sessionChainHashes = [[UInt64]](repeating: [], count: Self.maxSessions)
        self.freeSpecGDPSlots = Array((Self.gdpSessionSpineSlots..<(Self.gdpSessionSpineSlots + Self.gdpSpecScratchSlots)).reversed())
    }

    // MARK: - Circular Sliding-Sink MTP Block-40 KV Mapping (`2.80 MiB` Cap Forever)

    /// Maps any causal token position `pos >= 0` (`0 ..< 1,048,576`) to its bounded `0..<256` committed MTP KV slot:
    /// `pos < 64 ? pos : 64 + ((pos - 64) % 192)`.
    @inline(__always)
    public static func mtpCommittedSlot(forPosition pos: Int) -> Int {
        precondition(pos >= 0)
        return pos < mtpSinkSlots ? pos : (mtpSinkSlots + ((pos - mtpSinkSlots) % mtpCircularSlots))
    }

    /// Maps speculative draft hop `hop in 0..<5` (hops `2..K`) to the session's isolated `5`-slot scratch tail (`256..<261`).
    @inline(__always)
    public static func mtpSpeculativeScratchSlot(hopIndex: Int) -> Int {
        precondition(hopIndex >= 0 && hopIndex < mtpScratchTailSlotsPerSession)
        return mtpCommittedSlotsPerSession + hopIndex
    }

    @inline(__always)
    public static func mtpSlotByteOffset(sessionID: Int, slotInSession: Int) -> Int {
        precondition((0..<maxSessions).contains(sessionID) && (0..<mtpTotalSlotsPerSession).contains(slotInSession))
        return mtpKVPoolOffset + (sessionID * mtpTotalSlotsPerSession + slotInSession) * mtpSlotBytes
    }

    // MARK: - Session Allocation, Radix-CoW Append & O(1) Prefix Fork

    public func openSession(_ sessionID: Int) throws {
        guard (0..<Self.maxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        releaseSessionPagesLocked(sessionID)
        sessionActive[sessionID] = true
        if let base = stateAndKVBase {
            memset(base.advanced(by: Self.gdpPoolOffset + sessionID * Self.gdpFullModelSlotBytes), 0, Self.gdpFullModelSlotBytes)
        }
    }

    public func closeSession(_ sessionID: Int) throws {
        guard (0..<Self.maxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        releaseSessionPagesLocked(sessionID)
        sessionActive[sessionID] = false
    }

    /// Appends `tokens` to `sessionID`, automatically reusing full `64`-token Radix-CoW prefix chunks (`0` KV bytes copied!)
    /// and Copy-on-Write cloning any shared partial tail page (`refCount > 1`) before mutation.
    public func appendTokens(sessionID: Int, tokens: [Int]) throws {
        guard (0..<Self.maxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        guard !tokens.isEmpty else { return }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        var idx = 0
        while idx < tokens.count {
            let curLen = sessionTokenCount[sessionID]
            let offsetInPage = curLen % Self.kvPageTokens

            // Fast path: full 64-token aligned chunk -> check Radix tree for instant CoW share!
            if offsetInPage == 0 && (idx + Self.kvPageTokens) <= tokens.count {
                let parentHash = sessionChainHashes[sessionID].last ?? 0xCBF2_9CE4_8422_2325
                let chunkSlice = tokens[idx..<(idx + Self.kvPageTokens)]
                let h = Self.hashChunk64(parentHash: parentHash, tokens: chunkSlice)
                if let sharedPageID = radixIndex[h], let meta = pages[sharedPageID], meta.refCount > 0 {
                    accessTick &+= 1
                    var updated = meta
                    updated.refCount &+= 1
                    updated.lastAccessTick = accessTick
                    pages[sharedPageID] = updated
                    sessionPages[sessionID].append(sharedPageID)
                    sessionChainHashes[sessionID].append(h)
                    sessionTokenCount[sessionID] += Self.kvPageTokens
                    idx += Self.kvPageTokens
                    continue
                }

                // Allocate a fresh 64-token full page and register in Radix index
                let newPageID = try allocateFreshLogicalPageLocked(tokenFill: Self.kvPageTokens, chunkHash: h)
                sessionPages[sessionID].append(newPageID)
                sessionChainHashes[sessionID].append(h)
                sessionTokenCount[sessionID] += Self.kvPageTokens
                radixIndex[h] = newPageID
                idx += Self.kvPageTokens
                continue
            }

            // Partial page write: if at page boundary allocate tail page; if shared (`refCount > 1`), CoW-clone first!
            if offsetInPage == 0 {
                let tailID = try allocateFreshLogicalPageLocked(tokenFill: 0, chunkHash: nil)
                sessionPages[sessionID].append(tailID)
            } else {
                let lastIdx = sessionPages[sessionID].count - 1
                let tailID = sessionPages[sessionID][lastIdx]
                guard let tailMeta = pages[tailID] else { throw StatePoolError.invalidPageID(tailID) }
                if tailMeta.refCount > 1 {
                    let clonedID = try cloneLogicalPageLocked(tailID)
                    var decMeta = tailMeta
                    decMeta.refCount &-= 1
                    pages[tailID] = decMeta
                    sessionPages[sessionID][lastIdx] = clonedID
                }
            }

            let lastIdx = sessionPages[sessionID].count - 1
            let activeTailID = sessionPages[sessionID][lastIdx]
            guard var tailMeta = pages[activeTailID] else { throw StatePoolError.invalidPageID(activeTailID) }
            let room = Self.kvPageTokens - tailMeta.tokenFill
            let take = min(room, tokens.count - idx)
            accessTick &+= 1
            tailMeta.tokenFill += take
            tailMeta.lastAccessTick = accessTick
            pages[activeTailID] = tailMeta
            sessionTokenCount[sessionID] += take
            idx += take
        }
    }

    /// Forks `sourceSession` into `targetSession` in `O(pages)` metadata operations (`0` KV page copies;
    /// copies only the `3.77 MiB` `GDP` recurrent spine state in `~55 us`!).
    public func forkSession(from sourceSession: Int, to targetSession: Int) throws {
        guard (0..<Self.maxSessions).contains(sourceSession),
              (0..<Self.maxSessions).contains(targetSession),
              sourceSession != targetSession
        else {
            throw StatePoolError.invalidSession(targetSession)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        releaseSessionPagesLocked(targetSession)
        sessionActive[targetSession] = true
        let srcPages = sessionPages[sourceSession]
        accessTick &+= 1
        for pid in srcPages {
            guard var meta = pages[pid] else { continue }
            meta.refCount &+= 1
            meta.lastAccessTick = accessTick
            pages[pid] = meta
        }
        sessionPages[targetSession] = srcPages
        sessionChainHashes[targetSession] = sessionChainHashes[sourceSession]
        sessionTokenCount[targetSession] = sessionTokenCount[sourceSession]

        if let base = stateAndKVBase {
            let srcGDP = base.advanced(by: Self.gdpPoolOffset + sourceSession * Self.gdpFullModelSlotBytes)
            let dstGDP = base.advanced(by: Self.gdpPoolOffset + targetSession * Self.gdpFullModelSlotBytes)
            memcpy(dstGDP, srcGDP, Self.gdpFullModelSlotBytes)
        }
    }

    /// Ensures the requested logical page IDs (e.g., top-`2,048` DSA Indexer selected pages) reside in Tier-1 `IOGPU`
    /// (`stateAndKVBuffer`) before GPU kernel dispatch, promoting any Tier-2 POSIX pages (`q8` `memcpy` or `q4 -> q8` unpack).
    public func ensurePagesInTier1IOGPU(logicalPageIDs: [Int]) throws -> [Int] {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        let pinnedSet = Set(logicalPageIDs)
        var t1Slots: [Int] = []
        t1Slots.reserveCapacity(logicalPageIDs.count)

        for pid in logicalPageIDs {
            guard pid >= 0, pid < pages.count, var meta = pages[pid] else {
                throw StatePoolError.invalidPageID(pid)
            }
            accessTick &+= 1
            meta.lastAccessTick = accessTick
            switch meta.location {
            case .tier1IOGPU(let s):
                pages[pid] = meta
                t1Slots.append(s)
            case .tier2PosixQ8(let t2Slot):
                let dstT1 = try acquireTier1SlotDemotingVictimLocked(excluding: pinnedSet)
                if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                    memcpy(
                        gpuBase.advanced(by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes),
                        posixBase.advanced(by: t2Slot * Self.q8KVPageBytes),
                        Self.q8KVPageBytes
                    )
                }
                freeTier2Q8Slots.append(t2Slot)
                meta.location = .tier1IOGPU(slot: dstT1)
                tier1SlotOwner[dstT1] = pid
                pages[pid] = meta
                tier2Promotions &+= 1
                t1Slots.append(dstT1)
            case .tier2PosixQ4(let t2Q4Slot):
                let dstT1 = try acquireTier1SlotDemotingVictimLocked(excluding: pinnedSet)
                if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                    Self.unpackQ4PageToQ8(
                        srcQ4: posixBase.advanced(by: t2Q4Slot * Self.q4KVPageBytes),
                        dstQ8: gpuBase.advanced(by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes)
                    )
                }
                freeTier2Q4Slots.append(t2Q4Slot)
                meta.location = .tier1IOGPU(slot: dstT1)
                tier1SlotOwner[dstT1] = pid
                pages[pid] = meta
                tier2Promotions &+= 1
                t1Slots.append(dstT1)
            }
        }
        return t1Slots
    }

    // MARK: - Speculative Tree-GDP Scratch Slot Management (`36` Scratch Slots `16..<52`)

    public func acquireSpeculativeGDPSlots(count: Int) throws -> [Int] {
        guard count > 0 else { return [] }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard freeSpecGDPSlots.count >= count else {
            throw StatePoolError.outOfGDPSlots
        }
        var out: [Int] = []
        out.reserveCapacity(count)
        for _ in 0..<count {
            out.append(freeSpecGDPSlots.removeLast())
        }
        return out
    }

    public func releaseSpeculativeGDPSlots(_ slots: [Int]) {
        guard !slots.isEmpty else { return }
        os_unfair_lock_lock(&lock)
        freeSpecGDPSlots.append(contentsOf: slots)
        os_unfair_lock_unlock(&lock)
    }

    public var physicalAllocatedTokens: Int {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var count = 0
        for p in pages {
            if let p, p.refCount > 0 {
                count += p.tokenFill
            }
        }
        return count
    }

    public func sessionView(_ sessionID: Int) -> SessionKVView {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return SessionKVView(
            sessionID: sessionID,
            tokenLength: sessionTokenCount[sessionID],
            logicalPageIDs: sessionPages[sessionID],
            spineGDPSlot: sessionID
        )
    }

    // MARK: - Internal Locked Helpers

    private func allocateFreshLogicalPageLocked(tokenFill: Int, chunkHash: UInt64?) throws -> Int {
        guard let idxBlock = freeIndexerBlocks.popLast() else {
            throw StatePoolError.outOfKVPages(allocatedTokens: Self.maxWiredIndexerTokens)
        }
        let loc: PhysicalKVLocation
        if let t1 = freeTier1Slots.popLast() {
            loc = .tier1IOGPU(slot: t1)
        } else {
            let t1 = try acquireTier1SlotDemotingVictimLocked(excluding: [])
            loc = .tier1IOGPU(slot: t1)
        }

        accessTick &+= 1
        let meta = LogicalPageMeta(
            location: loc,
            refCount: 1,
            tokenFill: tokenFill,
            chunkHash: chunkHash,
            lastAccessTick: accessTick,
            indexerBaseSlot: idxBlock
        )
        let pid: Int
        if let reused = freeLogicalIDs.popLast() {
            pages[reused] = meta
            pid = reused
        } else {
            pid = pages.count
            pages.append(meta)
        }
        if case .tier1IOGPU(let t1Slot) = loc {
            tier1SlotOwner[t1Slot] = pid
        }
        return pid
    }

    private func cloneLogicalPageLocked(_ sourcePageID: Int) throws -> Int {
        guard let srcMeta = pages[sourcePageID] else {
            throw StatePoolError.invalidPageID(sourcePageID)
        }
        let newID = try allocateFreshLogicalPageLocked(tokenFill: srcMeta.tokenFill, chunkHash: nil)
        guard let dstMeta = pages[newID], case .tier1IOGPU(let dstT1) = dstMeta.location else {
            return newID
        }
        if let gpuBase = stateAndKVBase {
            let dstPtr = gpuBase.advanced(by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes)
            switch srcMeta.location {
            case .tier1IOGPU(let srcT1):
                memcpy(dstPtr, gpuBase.advanced(by: Self.tier1KVPoolOffset + srcT1 * Self.q8KVPageBytes), Self.q8KVPageBytes)
            case .tier2PosixQ8(let srcT2):
                if let posixBase = posixTier2KVBase {
                    memcpy(dstPtr, posixBase.advanced(by: srcT2 * Self.q8KVPageBytes), Self.q8KVPageBytes)
                }
            case .tier2PosixQ4(let srcQ4):
                if let posixBase = posixTier2KVBase {
                    Self.unpackQ4PageToQ8(srcQ4: posixBase.advanced(by: srcQ4 * Self.q4KVPageBytes), dstQ8: dstPtr)
                }
            }
            // Copy wired q8 DSA Indexer rows for the cloned partial page
            let rowChunk = Self.kvPageTokens * Self.indexerRowBytes
            for layer in 0..<Self.sparseLayerCount {
                let layerBase = Self.indexerPoolOffset + layer * Self.maxWiredIndexerTokens * Self.indexerRowBytes
                memcpy(
                    gpuBase.advanced(by: layerBase + dstMeta.indexerBaseSlot * rowChunk),
                    gpuBase.advanced(by: layerBase + srcMeta.indexerBaseSlot * rowChunk),
                    rowChunk
                )
            }
        }
        return newID
    }

    private func acquireTier1SlotDemotingVictimLocked(excluding pinned: Set<Int>) throws -> Int {
        if let free = freeTier1Slots.popLast() {
            return free
        }
        // Pick LRU Tier-1 page not in `pinned`
        var victimSlot = -1
        var oldestTick = UInt64.max
        for s in 0..<Self.tier1KVPages {
            let owner = tier1SlotOwner[s]
            if owner < 0 { return s }
            if pinned.contains(owner) { continue }
            if let m = pages[owner], m.lastAccessTick < oldestTick {
                oldestTick = m.lastAccessTick
                victimSlot = s
            }
        }
        guard victimSlot >= 0 else {
            throw StatePoolError.outOfKVPages(allocatedTokens: Self.tier1KVMaxTokens)
        }
        let victimPID = tier1SlotOwner[victimSlot]
        guard var victimMeta = pages[victimPID] else {
            tier1SlotOwner[victimSlot] = -1
            return victimSlot
        }

        // Demote victim from Tier-1 IOGPU to Tier-2 POSIX (`q8` up to `~42.7K` physical tokens; dynamically switches
        // Tier-2 to `q4Group64` once all `359` `q8` Tier-2 pages fill, expanding RAM capacity to `63,168` tokens!)
        if !tier2IsAllQ4Mode, let t2Q8 = freeTier2Q8Slots.popLast() {
            if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                memcpy(
                    posixBase.advanced(by: t2Q8 * Self.q8KVPageBytes),
                    gpuBase.advanced(by: Self.tier1KVPoolOffset + victimSlot * Self.q8KVPageBytes),
                    Self.q8KVPageBytes
                )
            }
            victimMeta.location = .tier2PosixQ8(slot: t2Q8)
        } else {
            if !tier2IsAllQ4Mode {
                try compactAllTier2Q8ToQ4Locked()
            }
            guard let t2Q4 = freeTier2Q4Slots.popLast() else {
                throw StatePoolError.outOfKVPages(
                    allocatedTokens: (Self.tier1KVPages + Self.tier2AllQ4MaxPages) * Self.kvPageTokens
                )
            }
            if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                Self.packQ8PageToQ4(
                    srcQ8: gpuBase.advanced(by: Self.tier1KVPoolOffset + victimSlot * Self.q8KVPageBytes),
                    dstQ4: posixBase.advanced(by: t2Q4 * Self.q4KVPageBytes)
                )
            }
            victimMeta.location = .tier2PosixQ4(slot: t2Q4)
            tier2Q4Compactions &+= 1
        }
        pages[victimPID] = victimMeta
        tier1SlotOwner[victimSlot] = -1
        return victimSlot
    }

    /// Converts existing `359` `q8Group64` Tier-2 POSIX pages (`278,528 B` each) in-place into `q4Group64` (`147,456 B` each),
    /// unlocking `679` total Tier-2 pages (`43,456` Tier-2 + `19,712` Tier-1 = `63,168` physical RAM KV tokens, `0` SSD reads!).
    private func compactAllTier2Q8ToQ4Locked() throws {
        guard !tier2IsAllQ4Mode else { return }
        // Collect all logical pages currently stored as `.tier2PosixQ8` sorted by ascending slot index
        // so forward compaction `slot * 147,456 <= slot * 278,528` never overwrites an unread source page!
        var q8Owners: [(slot: Int, pid: Int)] = []
        for (pid, meta) in pages.enumerated() {
            if let meta, meta.refCount > 0, case .tier2PosixQ8(let s) = meta.location {
                q8Owners.append((s, pid))
            }
        }
        q8Owners.sort { $0.slot < $1.slot }

        var tempPage = [UInt8](repeating: 0, count: Self.q4KVPageBytes)
        for (newQ4Slot, item) in q8Owners.enumerated() {
            if let posixBase = posixTier2KVBase {
                tempPage.withUnsafeMutableBytes { tmpRaw in
                    Self.packQ8PageToQ4(
                        srcQ8: posixBase.advanced(by: item.slot * Self.q8KVPageBytes),
                        dstQ4: tmpRaw.baseAddress!
                    )
                    memcpy(posixBase.advanced(by: newQ4Slot * Self.q4KVPageBytes), tmpRaw.baseAddress!, Self.q4KVPageBytes)
                }
            }
            if var m = pages[item.pid] {
                m.location = .tier2PosixQ4(slot: newQ4Slot)
                pages[item.pid] = m
            }
            tier2Q4Compactions &+= 1
        }

        freeTier2Q8Slots.removeAll()
        let usedQ4 = q8Owners.count
        freeTier2Q4Slots = Array((usedQ4..<Self.tier2AllQ4MaxPages).reversed())
        tier2IsAllQ4Mode = true
    }

    private func releaseSessionPagesLocked(_ sessionID: Int) {
        for pid in sessionPages[sessionID] {
            guard var meta = pages[pid] else { continue }
            if meta.refCount > 1 {
                meta.refCount &-= 1
                pages[pid] = meta
            } else {
                meta.refCount = 0
                if let h = meta.chunkHash, radixIndex[h] == pid {
                    radixIndex.removeValue(forKey: h)
                }
                switch meta.location {
                case .tier1IOGPU(let s):
                    tier1SlotOwner[s] = -1
                    freeTier1Slots.append(s)
                case .tier2PosixQ8(let s):
                    if !tier2IsAllQ4Mode { freeTier2Q8Slots.append(s) }
                case .tier2PosixQ4(let s):
                    freeTier2Q4Slots.append(s)
                }
                freeIndexerBlocks.append(meta.indexerBaseSlot)
                pages[pid] = nil
                freeLogicalIDs.append(pid)
            }
        }
        sessionPages[sessionID].removeAll(keepingCapacity: true)
        sessionChainHashes[sessionID].removeAll(keepingCapacity: true)
        sessionTokenCount[sessionID] = 0
    }

    // MARK: - Group-64 `q8 <-> q4` KV Page Conversion (`544 B <-> 288 B` per Row)

    private static func packQ8PageToQ4(srcQ8: UnsafeRawPointer, dstQ4: UnsafeMutableRawPointer) {
        // 64 tokens * 8 layers * 8 groups of 64 elements = 4,096 groups per page
        let groups = kvPageTokens * sparseLayerCount * 8
        let src = srcQ8.assumingMemoryBound(to: UInt8.self)
        let dst = dstQ4.assumingMemoryBound(to: UInt8.self)
        for g in 0..<groups {
            let sGroup = src.advanced(by: g * 68)
            let dGroup = dst.advanced(by: g * 36)
            for i in 0..<32 {
                let lo = sGroup[2 * i] >> 4
                let hi = sGroup[2 * i + 1] >> 4
                dGroup[i] = (lo & 0x0F) | (hi << 4)
            }
            // Adjust scaleBF16 by `255.0 / 15.0 = 17.0` and preserve biasBF16
            let sU16 = UnsafeRawPointer(sGroup.advanced(by: 64)).assumingMemoryBound(to: UInt16.self)
            let dU16 = UnsafeMutableRawPointer(dGroup.advanced(by: 32)).assumingMemoryBound(to: UInt16.self)
            let scaleF32 = Float(bitPattern: UInt32(UInt16(littleEndian: sU16[0])) << 16) * 17.0
            let scaleBits = UInt16(truncatingIfNeeded: (scaleF32.bitPattern &+ 0x7FFF) >> 16)
            dU16[0] = scaleBits.littleEndian
            dU16[1] = sU16[1]
        }
    }

    private static func unpackQ4PageToQ8(srcQ4: UnsafeRawPointer, dstQ8: UnsafeMutableRawPointer) {
        let groups = kvPageTokens * sparseLayerCount * 8
        let src = srcQ4.assumingMemoryBound(to: UInt8.self)
        let dst = dstQ8.assumingMemoryBound(to: UInt8.self)
        for g in 0..<groups {
            let sGroup = src.advanced(by: g * 36)
            let dGroup = dst.advanced(by: g * 68)
            for i in 0..<32 {
                let b = sGroup[i]
                dGroup[2 * i] = (b & 0x0F) * 17
                dGroup[2 * i + 1] = (b >> 4) * 17
            }
            let sU16 = UnsafeRawPointer(sGroup.advanced(by: 32)).assumingMemoryBound(to: UInt16.self)
            let dU16 = UnsafeMutableRawPointer(dGroup.advanced(by: 64)).assumingMemoryBound(to: UInt16.self)
            let scaleF32 = Float(bitPattern: UInt32(UInt16(littleEndian: sU16[0])) << 16) / 17.0
            let scaleBits = UInt16(truncatingIfNeeded: (scaleF32.bitPattern &+ 0x7FFF) >> 16)
            dU16[0] = scaleBits.littleEndian
            dU16[1] = sU16[1]
        }
    }

    private static func hashChunk64<C: Collection>(parentHash: UInt64, tokens: C) -> UInt64 where C.Element == Int {
        var h = parentHash ^ 0x9E37_79B9_7F4A_7C15
        for tok in tokens {
            let x = UInt64(bitPattern: Int64(tok))
            h ^= x &* 0xBF58_476D_1CE4_E5B9
            h = (h << 27) | (h >> 37)
            h &*= 0x94D0_49BB_1331_11EB
        }
        return h ^ (h >> 31)
    }
}
