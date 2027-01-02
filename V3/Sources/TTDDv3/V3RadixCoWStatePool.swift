import Darwin
import Foundation
import MetalBackend

/// Decoupled `65,536`-Tok Wired `FP8`/`q8` DSA Indexer + Two-Tier Radix-CoW Sparse MQA KV +
/// Circular Sliding-Sink MTP Block-40 KV (`256` committed + `5` scratch/session) +
/// `57`-Slot `32`-Layer `BF16` `GDP` Recurrent State Pool (`V2-M1.3`).
public final class V2RadixCoWStatePool: @unchecked Sendable {
    // Geometry constants
    public static let maxSessions: Int = 16
    public static let sparseLayerCount: Int = 8
    public static let gdpLayerCount: Int = 32
    public static let kvPageTokens: Int = 64
    /// Hard wired indexer/context capacity per state pool: `1,024` pages × `64`
    /// tokens = **`65,536` tokens** (a single session or 16×4K sessions both cap
    /// here). Appending beyond this fails closed with `outOfKVPages(65536)`;
    /// `maxContextTokens` below is only the MTP position-ring bound (1M).
    public static let maxPagesPerSession: Int = 1_024 // 1,024 * 64 = 65,536 tokens
    public static let maxContextTokens: Int = 1_048_576
    private static let radixSeedHash: UInt64 = 0xCBF2_9CE4_8422_2325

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
    public static let gdpSpecScratchSlots: Int = 16   // slots 16..<32 (S*(V-1)<=16 concurrent scratch slots)
    public static let gdpPrefixCheckpointSlots: Int = 5 // slots 52..<57
    public static let gdpTotalSlots: Int = gdpSessionSpineSlots + gdpSpecScratchSlots + gdpPrefixCheckpointSlots // 57
    public static let gdpPoolOffset: Int = V2Constants.alignUp(mtpKVPoolOffset + mtpKVPoolBytes, to: V2Constants.pageSize)
    public static let gdpPoolBytes: Int = gdpTotalSlots * gdpFullModelSlotBytes // 225,533,952 B

    // 5. Tier-2 Unwired POSIX Sparse MQA KV Page Pool (`95.50 MiB` = `100,139,008 B`).
    //    Address slots are 16-KiB pages: q8 uses 17 and q4 uses 9. A mixed
    //    359-q8 + 1-q4 layout holds the specified 360 T2 pages (42,752 RAM tokens).
    //    The arena fits at most 679 all-q4 pages, hence 63,168 total RAM tokens;
    //    the architecture's 64,768-token q4 figure is not physically representable.
    public static let q4KVRowBytes: Int = 288
    public static let q4KVPageBytes: Int = kvPageTokens * sparseLayerCount * q4KVRowBytes // 147,456 B / 64-tok 8-layer page
    public static let tier2AddressPageCount: Int = V2MemoryArena.posixTier2KVBytes / V2Constants.pageSize // 6,112 pages
    public static let tier2Q8AddressPages: Int = q8KVPageBytes / V2Constants.pageSize // 17
    public static let tier2Q4AddressPages: Int = q4KVPageBytes / V2Constants.pageSize // 9
    public static let tier2InitialQ8Pages: Int = V2MemoryArena.posixTier2KVBytes / q8KVPageBytes // 359
    public static let tier2DefaultMaxPages: Int = 360 // 359 q8 + one q4 in the final 9 address pages
    public static let tier2AllQ4MaxPages: Int = tier2AddressPageCount / tier2Q4AddressPages // 679
    public static let tier2MaxLogicalPages: Int = tier2AllQ4MaxPages
    /// Tier-3 SSD page pool: at most one fixed-stride q8 page per wired indexer
    /// block (`1,024` pages = `65,536` tokens = `285 MiB` sparse per-rank file).
    public static let tier3MaxPages: Int = maxPagesPerSession
    public static let tier3PageStrideBytes: Int = q8KVPageBytes
    public static let maxRAMKVTokensDefault: Int = (tier1KVPages + tier2DefaultMaxPages) * kvPageTokens // 42,752
    public static let maxRAMKVTokensQ4: Int = (tier1KVPages + tier2AllQ4MaxPages) * kvPageTokens // 63,168
    // Legacy split constants retained for source compatibility; the allocator does not use them.
    public static let tier2Q8HalfPages: Int = 180
    public static let tier2Q4HalfOffset: Int = tier2Q8HalfPages * q8KVPageBytes
    public static let tier2Q4HalfPages: Int = (V2MemoryArena.posixTier2KVBytes - tier2Q4HalfOffset) / q4KVPageBytes

    public enum StatePoolError: Error, CustomStringConvertible, Sendable {
        case invalidSession(Int)
        case sessionNotOpen(Int)
        case outOfKVPages(allocatedTokens: Int)
        case outOfGDPSlots
        case invalidPageID(Int)
        case invalidMTPPosition(Int)
        case invalidGDPSlot(Int)
        case corruptSessionState(Int)
        case hashCollision(UInt64)
        case stateInvariant(String)
        case invalidPrefixRange(String)
        case prefixMismatch(String)
        case checkpointReleased(String)
        case checkpointOwnerMismatch(String)
        case missingGDSPrefixCheckpoint(UInt64)
        case gdpCheckpointInUse(Int)
        case invalidCheckpointRestore(String)
        case diskIOFailure(String)

        public var description: String {
            switch self {
            case .invalidSession(let s): return "invalid session slot \(s)"
            case .sessionNotOpen(let s): return "session slot \(s) is not open"
            case .outOfKVPages(let tok): return "exhausted T1+T2 RAM KV pages at \(tok) physical tokens"
            case .outOfGDPSlots: return "exhausted speculative Tree-GDP scratch slots"
            case .invalidPageID(let id): return "invalid logical KV page ID \(id)"
            case .invalidMTPPosition(let p): return "MTP position \(p) outside 0..<\(V2RadixCoWStatePool.maxContextTokens)"
            case .invalidGDPSlot(let s): return "invalid or unowned GDP slot \(s)"
            case .corruptSessionState(let s): return "corrupt partial-page hash state in session \(s)"
            case .hashCollision(let h): return "XXH64 collision for Radix chunk \(h)"
            case .stateInvariant(let message): return "state-pool invariant failed: \(message)"
            case .invalidPrefixRange(let message): return "invalid token-prefix range: \(message)"
            case .prefixMismatch(let message): return "token-prefix mismatch: \(message)"
            case .checkpointReleased(let id): return "token-prefix checkpoint \(id) is released"
            case .checkpointOwnerMismatch(let id): return "token-prefix checkpoint \(id) belongs to another state pool"
            case .missingGDSPrefixCheckpoint(let hash): return "no GDP checkpoint exists for exact prefix hash \(hash)"
            case .gdpCheckpointInUse(let slot): return "GDP checkpoint slot \(slot) is still retained"
            case .invalidCheckpointRestore(let message): return "invalid token-prefix checkpoint restore: \(message)"
            case .diskIOFailure(let message): return "KV disk-tier I/O failed: \(message)"
            }
        }
    }

    public enum PhysicalKVLocation: Equatable, Sendable {
        case tier1IOGPU(slot: Int) // logical T1 page slot
        case tier2PosixQ8(slot: Int) // 16-KiB address-page start; q8 spans 17
        case tier2PosixQ4(slot: Int) // 16-KiB address-page start; q4 spans 9
        /// Cold `F_NOCACHE` SSD page (lossless q8 or compacted q4); third tier keeps
        /// RAM bounded when many/long sessions exceed the 42.7K/63.2K in-RAM pages.
        case tier3Disk(slot: Int, isQ4: Bool)
    }

    private struct LogicalPageMeta {
        var location: PhysicalKVLocation
        var refCount: UInt16
        var tokenFill: Int // 0..64
        var chunkHash: UInt64?
        var lastAccessTick: UInt64
        var indexerBaseSlot: Int // 64-token aligned block in `0..<1024` (`65,536 / 64`)
    }

    public struct LogicalPageBinding: Equatable, Sendable {
        public let logicalPageID: Int
        public let tokenFill: Int
        public let indexerBaseSlot: Int // 64-token aligned block in `0..<1024` (`65,536 / 64`)
        public let location: PhysicalKVLocation

        public init(
            logicalPageID: Int,
            tokenFill: Int,
            indexerBaseSlot: Int,
            location: PhysicalKVLocation
        ) {
            self.logicalPageID = logicalPageID
            self.tokenFill = tokenFill
            self.indexerBaseSlot = indexerBaseSlot
            self.location = location
        }
    }

    public struct SessionKVView: Sendable {
        public let sessionID: Int
        public let tokenLength: Int
        public let logicalPageIDs: [Int]
        public let spineGDPSlot: Int
    }

    /// Exact serializable payload for a `64`-token-aligned prefix: lossless q8 KV
    /// pages, matching wired q8 indexer row blocks, and the full-model GDP slot.
    public struct PrefixSnapshotPayload: Sendable {
        public let tokens: [Int]
        public let q8Pages: [Data]
        public let indexerPages: [Data]
        public let gdpState: Data

        public init(
            tokens: [Int],
            q8Pages: [Data],
            indexerPages: [Data],
            gdpState: Data
        ) {
            self.tokens = tokens
            self.q8Pages = q8Pages
            self.indexerPages = indexerPages
            self.gdpState = gdpState
        }
    }

    /// Returns physical `indexerBaseSlot`, `tokenFill`, and current `location` for each requested logical page ID.
    public func describeLogicalPages(_ logicalPageIDs: [Int]) throws -> [LogicalPageBinding] {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var out: [LogicalPageBinding] = []
        out.reserveCapacity(logicalPageIDs.count)
        for pid in logicalPageIDs {
            guard pid >= 0 && pid < pages.count,
                  let meta = pages[pid],
                  meta.refCount > 0 && !deferredFreePages.contains(pid) else {
                throw StatePoolError.invalidPageID(pid)
            }
            out.append(
                LogicalPageBinding(
                    logicalPageID: pid,
                    tokenFill: meta.tokenFill,
                    indexerBaseSlot: meta.indexerBaseSlot,
                    location: meta.location
                )
            )
        }
        return out
    }

    /// Swaps a session's active `GDP` spine slot with one of its owned speculative scratch `GDP` slots in `O(1)`
    /// (`0` bytes copied across all 32 `GDP` layers!). Returns the session's previous spine slot, which is now registered
    /// inside `specGDPInUse` so the caller can return it cleanly via `releaseSpeculativeGDPSlots(_:)`.
    @discardableResult
    public func swapSessionSpineWithSpeculativeGDPSlot(
        sessionID: Int,
        speculativeSlot: Int
    ) throws -> Int {
        guard (0..<configuredMaxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard sessionActive[sessionID] else {
            throw StatePoolError.sessionNotOpen(sessionID)
        }
        guard (0..<configuredGDPSpineAndSpecCount).contains(speculativeSlot),
              specGDPInUse.contains(speculativeSlot)
        else {
            throw StatePoolError.invalidGDPSlot(speculativeSlot)
        }
        let oldSpineSlot = sessionSpineSlots[sessionID]
        guard oldSpineSlot != speculativeSlot else {
            return oldSpineSlot
        }
        specGDPInUse.remove(speculativeSlot)
        specGDPInUse.insert(oldSpineSlot)
        sessionSpineSlots[sessionID] = speculativeSlot
        return oldSpineSlot
    }

    /// A retained, single-owner token-prefix checkpoint. The object identity and
    /// pool identity prevent copied handles, foreign-pool restores, and double release.
    public final class TokenPrefixCheckpoint: @unchecked Sendable {
        public let id: UUID
        public let sourceSession: Int
        public let tokenCount: Int
        public let prefixHash: UInt64
        public let logicalPageIDs: [Int]
        public let partialTokenCount: Int
        public let gdpCheckpointSlot: Int

        fileprivate let ownerID: ObjectIdentifier
        fileprivate let chainHashes: [UInt64]
        fileprivate let partialTokens: [Int]
        fileprivate let prefixTokens: [Int]
        fileprivate var released = false

        fileprivate init(
            id: UUID = UUID(),
            ownerID: ObjectIdentifier,
            sourceSession: Int,
            tokenCount: Int,
            prefixHash: UInt64,
            logicalPageIDs: [Int],
            partialTokenCount: Int,
            gdpCheckpointSlot: Int,
            chainHashes: [UInt64],
            partialTokens: [Int],
            prefixTokens: [Int]
        ) {
            self.id = id
            self.ownerID = ownerID
            self.sourceSession = sourceSession
            self.tokenCount = tokenCount
            self.prefixHash = prefixHash
            self.logicalPageIDs = logicalPageIDs
            self.partialTokenCount = partialTokenCount
            self.gdpCheckpointSlot = gdpCheckpointSlot
            self.chainHashes = chainHashes
            self.partialTokens = partialTokens
            self.prefixTokens = prefixTokens
        }
    }

    private struct TokenPrefixPlan {
        var pageIDs: [Int]
        let chainHashes: [UInt64]
        let partialTokens: [Int]
        let prefixTokens: [Int]
        let prefixHash: UInt64
        let partialSourcePageID: Int?
        let requiresPartialClone: Bool
    }

    private let stateAndKVBase: UnsafeMutableRawPointer?
    private let posixTier2KVBase: UnsafeMutableRawPointer?
    // Raw arena pointers must not outlive their backing allocation.
    private let retainedArena: V2MemoryArena?
    private let diskFD: Int32
    private let diskFileURL: URL?

    private var lock = os_unfair_lock_s()
    private var accessTick: UInt64 = 1
    /// Monotonic counter incremented whenever ANY Tier-1 KV page slot is evicted/demoted/freed
    /// or ANY session's page-ID list changes (open/close/fork/restore/new page/CoW clone/Radix dedup).
    /// Unchanged on the `63/64` single-token decode steps that merely append into an already-Tier-1
    /// unshared partial tail page (`V3-IDEA-22` / `V3-IDEA-51` `O(1)` `selectedRows` cache!).
    private var tier1TopologyGeneration: UInt64 = 1

    // Logical pages
    private var pages: [LogicalPageMeta?] = []
    private var pageTokens: [[Int]?] = [] // exact token IDs for collision verification
    private var freeLogicalIDs: [Int] = []
    private var radixIndex: [UInt64: Int] = [:] // chained 64-token chunk hash -> full logicalPageID

    // Physical slot pools
    private var freeTier1Slots: [Int]
    private var tier1SlotOwner: [Int] // physical T1 slot -> logicalPageID (-1 if free)
    private var tier1PinEpoch: [UInt64] = [] // nonzero while a GPU command buffer may read the slot
    private var deferredFreePages: Set<Int> = []
    // Tier-2 free ranges are measured in 16-KiB address pages, not logical KV pages.
    private var tier2FreeRanges: [(start: Int, count: Int)] = []
    private var tier2Q8PageCount: Int = 0
    private var tier2Q4PageCount: Int = 0
    private var freeTier3Slots: [Int]
    private var tier3DiskPageCount: Int = 0
    private var freeIndexerBlocks: [Int] // 1,024 blocks of 64 tokens = 65,536 wired FP8/q8 indexer tokens

    // Sessions (0..<16)
    private var sessionActive: [Bool]
    private var sessionTokenCount: [Int]
    private var sessionPages: [[Int]]
    private var sessionChainHashes: [[UInt64]]
    // Exact tokens for the current partial tail. Storing them lets fragmented
    // appends use the same one-shot XXH64 as an aligned 64-token append.
    private var sessionPartialTokens: [[Int]]
    // Dynamic mapping from sessionID (0..<configuredMaxSessions) -> active full-model GDP spine slot.
    // Allows `O(1)` zero-copy Tree-GDP state commits by swapping with a speculative scratch slot!
    private var sessionSpineSlots: [Int]
    public let configuredMaxSessions: Int
    private let configuredGDPSpineAndSpecCount: Int
    private let configuredGDPTotalSlots: Int

    // GDP slots
    private var freeSpecGDPSlots: [Int]
    private var specGDPInUse: Set<Int> = []
    private var radixGDPCheckpoints: [UInt64: Int] = [:] // prefix hash -> checkpoint GDP slot (52..<57)
    private var checkpointGDPInUse: Set<Int> = []
    private var gdpCheckpointRetainCounts: [Int: Int] = [:]
    private var tokenOwnedGDSCheckpointSlots: Set<Int> = []
    private var externalGDSCheckpointSlots: Set<Int> = []
    private var nextCheckpointClock: Int = 0

    // Telemetry (must stay 0 across 40,500-token 4-session gate!)
    public private(set) var kvSSDReads: UInt64 = 0
    public private(set) var indexerSSDReads: UInt64 = 0
    public private(set) var tier2Promotions: UInt64 = 0
    public private(set) var tier2Q4Compactions: UInt64 = 0
    public private(set) var kvSSDSpills: UInt64 = 0
    public private(set) var tier3Loads: UInt64 = 0

    public var diskEnabled: Bool { diskFD >= 0 }
    public var diskFilePath: String? { diskFileURL?.path }
    public var tier3DiskPages: Int {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return tier3DiskPageCount
    }

    public init(arena: V2MemoryArena? = nil, kvDiskDirectory: URL? = nil) {
        let profile = arena?.profile ?? .baseline4032
        let isS4Profile = (profile == .sessions44032)
        let maxSess = isS4Profile ? 4 : Self.maxSessions
        let specCount = isS4Profile ? 8 : Self.gdpSpecScratchSlots
        let ckptCount = isS4Profile ? 3 : Self.gdpPrefixCheckpointSlots
        let totalGDP = maxSess + specCount + ckptCount
        let stateLimit = arena?.stateAndKVBuffer.length ?? profile.stateAndKVBytes
        precondition(
            Self.gdpPoolOffset + totalGDP * Self.gdpFullModelSlotBytes <= stateLimit,
            "stateAndKVBuffer sub-allocations exceed profile stateAndKVBytes (\(stateLimit) B)"
        )
        precondition(
            Self.mtpKVPoolBytes <= 2_936_012,
            "MTP Block-40 KV exceeds 2.80 MiB ceiling"
        )
        self.configuredMaxSessions = maxSess
        self.configuredGDPSpineAndSpecCount = maxSess + specCount
        self.configuredGDPTotalSlots = totalGDP

        self.stateAndKVBase = arena?.stateAndKVBuffer.contents()
        self.posixTier2KVBase = arena?.posixTier2KV
        self.retainedArena = arena
        var openedDiskFD: Int32 = -1
        var openedDiskURL: URL? = nil
        if let directory = kvDiskDirectory {
            do {
                try FileManager.default.createDirectory(
                    at: directory, withIntermediateDirectories: true
                )
                let url = directory.appendingPathComponent("v3-kv-pages.bin")
                let fd = Darwin.open(url.path, O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR)
                if fd >= 0 {
                    _ = Darwin.fcntl(fd, F_NOCACHE, 1)
                    let fileBytes = off_t(Self.tier3MaxPages * Self.tier3PageStrideBytes)
                    if Darwin.ftruncate(fd, fileBytes) == 0 {
                        openedDiskFD = fd
                        openedDiskURL = url
                    } else {
                        Darwin.close(fd)
                    }
                }
            } catch {
                openedDiskFD = -1
                openedDiskURL = nil
            }
        }
        self.diskFD = openedDiskFD
        self.diskFileURL = openedDiskURL

        self.freeTier3Slots = openedDiskFD >= 0
            ? Array((0..<Self.tier3MaxPages).reversed())
            : []
        self.freeTier1Slots = Array((0..<Self.tier1KVPages).reversed())
        self.tier1SlotOwner = [Int](repeating: -1, count: Self.tier1KVPages)
        self.tier1PinEpoch = [UInt64](repeating: 0, count: Self.tier1KVPages)
        self.tier2FreeRanges = [(start: 0, count: Self.tier2AddressPageCount)]
        self.tier2Q8PageCount = 0
        self.tier2Q4PageCount = 0
        self.freeIndexerBlocks = Array((0..<Self.maxPagesPerSession).reversed())

        self.sessionActive = [Bool](repeating: false, count: maxSess)
        self.sessionTokenCount = [Int](repeating: 0, count: maxSess)
        self.sessionPages = [[Int]](repeating: [], count: maxSess)
        self.sessionChainHashes = [[UInt64]](repeating: [], count: maxSess)
        self.sessionPartialTokens = [[Int]](repeating: [], count: maxSess)
        self.sessionSpineSlots = Array(0..<maxSess)
        self.freeSpecGDPSlots = Array((maxSess..<(maxSess + specCount)).reversed())
    }

    deinit {
        if diskFD >= 0 {
            Darwin.close(diskFD)
        }
    }

    // MARK: - Circular Sliding-Sink MTP Block-40 KV Mapping (`2.80 MiB` Cap Forever)

    /// Maps any causal token position `pos >= 0` (`0 ..< 1,048,576`) to its bounded `0..<256` committed MTP KV slot:
    /// `pos < 64 ? pos : 64 + ((pos - 64) % 192)`.
    @inline(__always)
    public static func mtpCommittedSlot(forPosition pos: Int) -> Int {
        precondition((0..<maxContextTokens).contains(pos), "MTP position outside 0..<\(maxContextTokens)")
        return pos < mtpSinkSlots ? pos : (mtpSinkSlots + ((pos - mtpSinkSlots) % mtpCircularSlots))
    }

    public static func mtpCommittedSlotChecked(forPosition pos: Int) throws -> Int {
        guard (0..<maxContextTokens).contains(pos) else {
            throw StatePoolError.invalidMTPPosition(pos)
        }
        return mtpCommittedSlot(forPosition: pos)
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
        let offset = mtpKVPoolOffset + (sessionID * mtpTotalSlotsPerSession + slotInSession) * mtpSlotBytes
        precondition(offset >= mtpKVPoolOffset && offset + mtpSlotBytes <= mtpKVPoolOffset + mtpKVPoolBytes)
        return offset
    }

    // MARK: - Session Allocation, Radix-CoW Append & O(1) Prefix Fork

    public func openSession(_ sessionID: Int) throws {
        guard (0..<configuredMaxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        try releaseSessionPagesLocked(sessionID)
        sessionActive[sessionID] = true
        clearSessionRuntimeStateLocked(sessionID)
    }

    public func closeSession(_ sessionID: Int) throws {
        guard (0..<configuredMaxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        try releaseSessionPagesLocked(sessionID)
        sessionActive[sessionID] = false
        clearSessionRuntimeStateLocked(sessionID)
    }

    /// Appends `tokens` to `sessionID`, automatically reusing full `64`-token Radix-CoW prefix chunks (`0` KV bytes copied!)
    /// and Copy-on-Write cloning any shared partial tail page (`refCount > 1`) before mutation.
    public func appendTokens(sessionID: Int, tokens: [Int]) throws {
        guard (0..<configuredMaxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        guard !tokens.isEmpty else { return }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard sessionActive[sessionID] else { throw StatePoolError.sessionNotOpen(sessionID) }

        let seedHash = Self.radixSeedHash
        var idx = 0
        while idx < tokens.count {
            let curLen = sessionTokenCount[sessionID]
            let offsetInPage = curLen % Self.kvPageTokens

            if offsetInPage == 0 && idx + Self.kvPageTokens <= tokens.count {
                let parentHash = sessionChainHashes[sessionID].last ?? seedHash
                let chunkTokens = Array(tokens[idx..<(idx + Self.kvPageTokens)])
                let h = Self.hashChunk64(parentHash: parentHash, tokens: chunkTokens)
                if let sharedPageID = radixIndex[h] {
                    guard let meta = pages[sharedPageID],
                          meta.refCount > 0 && meta.tokenFill == Self.kvPageTokens else {
                        throw StatePoolError.invalidPageID(sharedPageID)
                    }
                    guard pageTokens[sharedPageID] != nil, pageTokens[sharedPageID]! == chunkTokens else {
                        throw StatePoolError.hashCollision(h)
                    }
                    accessTick &+= 1
                    tier1TopologyGeneration &+= 1
                    var updated = meta
                    updated.refCount &+= 1
                    updated.lastAccessTick = accessTick
                    pages[sharedPageID] = updated
                    sessionPages[sessionID].append(sharedPageID)
                    sessionChainHashes[sessionID].append(h)
                    sessionPartialTokens[sessionID].removeAll(keepingCapacity: true)
                    sessionTokenCount[sessionID] += Self.kvPageTokens
                    idx += Self.kvPageTokens
                    continue
                }

                let newPageID = try allocateFreshLogicalPageLocked(
                    tokenFill: Self.kvPageTokens,
                    chunkHash: h,
                    tokenIDs: chunkTokens
                )
                tier1TopologyGeneration &+= 1
                sessionPages[sessionID].append(newPageID)
                sessionChainHashes[sessionID].append(h)
                sessionPartialTokens[sessionID].removeAll(keepingCapacity: true)
                sessionTokenCount[sessionID] += Self.kvPageTokens
                radixIndex[h] = newPageID
                idx += Self.kvPageTokens
                continue
            }

            if offsetInPage == 0 {
                guard sessionPartialTokens[sessionID].isEmpty else {
                    throw StatePoolError.corruptSessionState(sessionID)
                }
                let parentHash = sessionChainHashes[sessionID].last ?? seedHash
                let tailID = try allocateFreshLogicalPageLocked(tokenFill: 0, chunkHash: nil, tokenIDs: [])
                tier1TopologyGeneration &+= 1
                sessionPages[sessionID].append(tailID)
                // This entry remains the parent hash until the tail becomes full.
                sessionChainHashes[sessionID].append(parentHash)
                sessionPartialTokens[sessionID] = []
            } else {
                guard !sessionPages[sessionID].isEmpty, !sessionPartialTokens[sessionID].isEmpty else {
                    throw StatePoolError.corruptSessionState(sessionID)
                }
                let lastIdx = sessionPages[sessionID].count - 1
                let tailID = sessionPages[sessionID][lastIdx]
                guard let tailMeta = pages[tailID],
                      sessionPartialTokens[sessionID].count == tailMeta.tokenFill else {
                    throw StatePoolError.corruptSessionState(sessionID)
                }
                if tailMeta.refCount > 1 {
                    let clonedID = try cloneLogicalPageLocked(tailID)
                    guard var oldAfterClone = pages[tailID], oldAfterClone.refCount > 0 else {
                        throw StatePoolError.invalidPageID(tailID)
                    }
                    oldAfterClone.refCount &-= 1
                    pages[tailID] = oldAfterClone
                    tier1TopologyGeneration &+= 1
                    sessionPages[sessionID][lastIdx] = clonedID
                }
            }

            let lastIdx = sessionPages[sessionID].count - 1
            let activeTailID = sessionPages[sessionID][lastIdx]
            guard var tailMeta = pages[activeTailID],
                  sessionPartialTokens[sessionID].count == tailMeta.tokenFill else {
                throw StatePoolError.corruptSessionState(sessionID)
            }
            let room = Self.kvPageTokens - tailMeta.tokenFill
            guard room > 0 else { throw StatePoolError.corruptSessionState(sessionID) }
            let take = min(room, tokens.count - idx)
            let newTailTokens = Array(tokens[idx..<(idx + take)])
            var tailTokens = sessionPartialTokens[sessionID]
            tailTokens.append(contentsOf: newTailTokens)
            for _ in newTailTokens {
                tailMeta.tokenFill += 1
                sessionTokenCount[sessionID] += 1
            }
            idx += take
            accessTick &+= 1
            tailMeta.lastAccessTick = accessTick
            pages[activeTailID] = tailMeta
            pageTokens[activeTailID] = tailTokens
            sessionPartialTokens[sessionID] = tailTokens

            if tailMeta.tokenFill == Self.kvPageTokens {
                // The chain entry still contains the parent hash for this partial page.
                let parentHash = sessionChainHashes[sessionID][lastIdx]
                let foldedHash = Self.hashChunk64(parentHash: parentHash, tokens: tailTokens)
                if let existingPageID = radixIndex[foldedHash], existingPageID != activeTailID {
                    guard let existingMeta = pages[existingPageID],
                          existingMeta.refCount > 0 && existingMeta.tokenFill == Self.kvPageTokens else {
                        throw StatePoolError.invalidPageID(existingPageID)
                    }
                    guard pageTokens[existingPageID] != nil, pageTokens[existingPageID]! == tailTokens else {
                        throw StatePoolError.hashCollision(foldedHash)
                    }
                    accessTick &+= 1
                    tier1TopologyGeneration &+= 1
                    var updated = existingMeta
                    updated.refCount &+= 1
                    updated.lastAccessTick = accessTick
                    pages[existingPageID] = updated
                    sessionPages[sessionID][lastIdx] = existingPageID
                    try releasePageReferenceLocked(activeTailID)
                } else {
                    var fullMeta = tailMeta
                    fullMeta.chunkHash = foldedHash
                    pages[activeTailID] = fullMeta
                    pageTokens[activeTailID] = tailTokens
                    radixIndex[foldedHash] = activeTailID
                }
                sessionChainHashes[sessionID][lastIdx] = foldedHash
                sessionPartialTokens[sessionID].removeAll(keepingCapacity: true)
            }
        }
    }

    /// Forks `sourceSession` into `targetSession` in `O(pages)` metadata operations (`0` KV page copies;
    /// copies only the `3.77 MiB` `GDP` recurrent spine state in `~55 us`!).
    public func forkSession(from sourceSession: Int, to targetSession: Int) throws {
        guard (0..<configuredMaxSessions).contains(sourceSession),
              (0..<configuredMaxSessions).contains(targetSession),
              sourceSession != targetSession
        else {
            throw StatePoolError.invalidSession(targetSession)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        guard sessionActive[sourceSession] else { throw StatePoolError.sessionNotOpen(sourceSession) }
        try releaseSessionPagesLocked(targetSession)
        sessionActive[targetSession] = true
        let srcPages = sessionPages[sourceSession]
        let srcHashes = sessionChainHashes[sourceSession]
        let srcPartial = sessionPartialTokens[sourceSession]
        let srcCount = sessionTokenCount[sourceSession]
        accessTick &+= 1
        for pid in srcPages {
            guard pages[pid] != nil else { throw StatePoolError.invalidPageID(pid) }
            pages[pid]!.refCount &+= 1
            pages[pid]!.lastAccessTick = accessTick
        }
        sessionPages[targetSession] = srcPages
        sessionChainHashes[targetSession] = srcHashes
        sessionPartialTokens[targetSession] = srcPartial
        sessionTokenCount[targetSession] = srcCount

        if let base = stateAndKVBase {
            let srcSpine = sessionSpineSlots[sourceSession]
            let dstSpine = sessionSpineSlots[targetSession]
            let srcGDPAddr = Int(bitPattern: base.advanced(by: Self.gdpPoolOffset + srcSpine * Self.gdpFullModelSlotBytes))
            let dstGDPAddr = Int(bitPattern: base.advanced(by: Self.gdpPoolOffset + dstSpine * Self.gdpFullModelSlotBytes))
            let gdpBytes = Self.gdpFullModelSlotBytes
            let workers = 8
            let chunk = gdpBytes / workers
            DispatchQueue.concurrentPerform(iterations: workers) { wk in
                let start = wk * chunk
                let len = (wk == workers - 1) ? (gdpBytes - start) : chunk
                guard let d = UnsafeMutableRawPointer(bitPattern: dstGDPAddr + start),
                      let s = UnsafeRawPointer(bitPattern: srcGDPAddr + start)
                else { return }
                memcpy(d, s, len)
            }
            // Copy all 256 committed Sliding-Sink MTP slots (`0..<256`, `173,056 B`); speculative scratch slots `256..<261` are overwritten on draft!
            let srcMTP = base.advanced(by: Self.mtpSlotByteOffset(sessionID: sourceSession, slotInSession: 0))
            let dstMTP = base.advanced(by: Self.mtpSlotByteOffset(sessionID: targetSession, slotInSession: 0))
            memcpy(dstMTP, srcMTP, Self.mtpCommittedSlotsPerSession * Self.mtpSlotBytes)
        }
    }

    /// Batch-forks `sourceSession` into multiple `targetSessions` (`e.g. 1..<16` = 15 forks) in ONE parallel memory sweep,
    /// reading `sourceSession`'s `3.77 MiB` `GDP` spine state into L2 cache ONCE and writing all target slots across P/E cores (`< 0.90 ms` for 15 forks!).
    public func forkSessionBatch(from sourceSession: Int, to targetSessions: [Int]) throws {
        guard (0..<configuredMaxSessions).contains(sourceSession) else {
            throw StatePoolError.invalidSession(sourceSession)
        }
        var uniqueTargets: [Int] = []
        uniqueTargets.reserveCapacity(targetSessions.count)
        for t in targetSessions {
            guard (0..<configuredMaxSessions).contains(t), t != sourceSession, !uniqueTargets.contains(t) else {
                throw StatePoolError.invalidSession(t)
            }
            uniqueTargets.append(t)
        }
        if uniqueTargets.isEmpty { return }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        guard sessionActive[sourceSession] else { throw StatePoolError.sessionNotOpen(sourceSession) }
        for t in uniqueTargets {
            try releaseSessionPagesLocked(t)
        }

        let srcPages = sessionPages[sourceSession]
        let srcHashes = sessionChainHashes[sourceSession]
        let srcPartial = sessionPartialTokens[sourceSession]
        let srcCount = sessionTokenCount[sourceSession]
        let addRefs = UInt16(uniqueTargets.count)
        accessTick &+= 1
        for pid in srcPages {
            guard pages[pid] != nil else { throw StatePoolError.invalidPageID(pid) }
            pages[pid]!.refCount &+= addRefs
            pages[pid]!.lastAccessTick = accessTick
        }
        for t in uniqueTargets {
            sessionActive[t] = true
            sessionPages[t] = srcPages
            sessionChainHashes[t] = srcHashes
            sessionPartialTokens[t] = srcPartial
            sessionTokenCount[t] = srcCount
        }

        if let base = stateAndKVBase {
            let srcSpine = sessionSpineSlots[sourceSession]
            let srcGDPAddr = Int(bitPattern: base.advanced(by: Self.gdpPoolOffset + srcSpine * Self.gdpFullModelSlotBytes))
            let dstGDPAddrs = uniqueTargets.map { t in
                Int(bitPattern: base.advanced(by: Self.gdpPoolOffset + sessionSpineSlots[t] * Self.gdpFullModelSlotBytes))
            }
            let gdpBytes = Self.gdpFullModelSlotBytes
            let chunks = 16 // 16 x ~247 KiB chunks -> each chunk of `srcGDP` stays resident in L2 while fanning out to all targets!
            let chunkBytes = V2Constants.alignUp(gdpBytes / chunks, to: 64)
            DispatchQueue.concurrentPerform(iterations: chunks) { c in
                let start = c * chunkBytes
                if start >= gdpBytes { return }
                let len = min(chunkBytes, gdpBytes - start)
                guard let sPtr = UnsafeRawPointer(bitPattern: srcGDPAddr + start) else { return }
                for dBase in dstGDPAddrs {
                    if let dPtr = UnsafeMutableRawPointer(bitPattern: dBase + start) {
                        memcpy(dPtr, sPtr, len)
                    }
                }
            }

            let mtpCopyBytes = Self.mtpCommittedSlotsPerSession * Self.mtpSlotBytes
            let srcMTPAddr = Int(bitPattern: base.advanced(by: Self.mtpSlotByteOffset(sessionID: sourceSession, slotInSession: 0)))
            let dstMTPAddrs = uniqueTargets.map { t in
                Int(bitPattern: base.advanced(by: Self.mtpSlotByteOffset(sessionID: t, slotInSession: 0)))
            }
            if let sMTP = UnsafeRawPointer(bitPattern: srcMTPAddr) {
                for dMTPBase in dstMTPAddrs {
                    if let dMTP = UnsafeMutableRawPointer(bitPattern: dMTPBase) {
                        memcpy(dMTP, sMTP, mtpCopyBytes)
                    }
                }
            }
        }
    }

    // MARK: - Token-prefix KV + GDP checkpoints

    /// Captures an exact token prefix without copying full shared KV pages.
    /// If `prefixTokens` is nil, the exact current session prefix is used. A
    /// historical partial tail is cloned only when its source page has grown;
    /// otherwise the tail is retained through CoW just like a full page.
    public func captureTokenPrefixCheckpoint(
        sessionID: Int,
        tokenCount: Int,
        prefixTokens: [Int]? = nil
    ) throws -> TokenPrefixCheckpoint {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard sessionActive[sessionID] else { throw StatePoolError.sessionNotOpen(sessionID) }
        var plan = try makeTokenPrefixPlanLocked(
            sessionID: sessionID,
            tokenCount: tokenCount,
            prefixTokens: prefixTokens
        )
        let isCurrentPrefix = tokenCount == sessionTokenCount[sessionID]
        if radixGDPCheckpoints[plan.prefixHash] == nil {
            guard isCurrentPrefix else {
                throw StatePoolError.missingGDSPrefixCheckpoint(plan.prefixHash)
            }
            let checkpointRange = configuredGDPSpineAndSpecCount..<configuredGDPTotalSlots
            guard checkpointRange.contains(where: { !checkpointGDPInUse.contains($0) }) else {
                throw StatePoolError.outOfGDPSlots
            }
        }

        var clonedPartialID: Int? = nil
        var retainedPages: [Int] = []
        do {
            if plan.requiresPartialClone {
                guard let sourceID = plan.partialSourcePageID else {
                    throw StatePoolError.invalidPrefixRange("partial source page is missing")
                }
                let newPartialID = try cloneLogicalPagePrefixLocked(
                    sourceID,
                    tokenCount: plan.partialTokens.count
                )
                clonedPartialID = newPartialID
                plan.pageIDs[plan.pageIDs.count - 1] = newPartialID
            }
            for (index, pid) in plan.pageIDs.enumerated() {
                if clonedPartialID != nil && index == plan.pageIDs.count - 1 { continue }
                try retainPageReferenceLocked(pid)
                retainedPages.append(pid)
            }
            let gdpSlot = try retainTokenGDSCheckpointLocked(
                prefixHash: plan.prefixHash,
                sourceSession: sessionID,
                isCurrentPrefix: isCurrentPrefix
            )
            return TokenPrefixCheckpoint(
                ownerID: ObjectIdentifier(self),
                sourceSession: sessionID,
                tokenCount: tokenCount,
                prefixHash: plan.prefixHash,
                logicalPageIDs: plan.pageIDs,
                partialTokenCount: plan.partialTokens.count,
                gdpCheckpointSlot: gdpSlot,
                chainHashes: plan.chainHashes,
                partialTokens: plan.partialTokens,
                prefixTokens: plan.prefixTokens
            )
        } catch {
            // Roll back only references acquired by this capture. The checkpoint
            // has not escaped, so no caller can observe a partially retained object.
            for pid in retainedPages.reversed() {
                try? releasePageReferenceLocked(pid)
            }
            if let clonedPartialID {
                try? releasePageReferenceLocked(clonedPartialID)
            }
            throw error
        }
    }

    /// Restores an active checkpoint into a session, replacing that session's old
    /// Radix state. Expected tokens are checked before any target mutation. MTP is
    /// deliberately reset to prevent draft/sibling leakage; KV/indexer and GDP are restored.
    public func restoreTokenPrefixCheckpoint(
        into targetSession: Int,
        checkpoint: TokenPrefixCheckpoint,
        expectedPrefixTokens: [Int]? = nil
    ) throws {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard (0..<configuredMaxSessions).contains(targetSession) else {
            throw StatePoolError.invalidSession(targetSession)
        }
        guard sessionActive[targetSession] else { throw StatePoolError.sessionNotOpen(targetSession) }
        guard checkpoint.ownerID == ObjectIdentifier(self) else {
            throw StatePoolError.checkpointOwnerMismatch(checkpoint.id.uuidString)
        }
        guard !checkpoint.released else {
            throw StatePoolError.checkpointReleased(checkpoint.id.uuidString)
        }
        let expected = expectedPrefixTokens ?? checkpoint.prefixTokens
        guard expected.count == checkpoint.tokenCount, expected == checkpoint.prefixTokens else {
            throw StatePoolError.prefixMismatch("restore expected tokens do not match checkpoint \(checkpoint.id)")
        }
        var requiredReferences: [Int: Int] = [:]
        for pid in checkpoint.logicalPageIDs {
            guard let meta = pages[pid], meta.refCount > 0, !deferredFreePages.contains(pid) else {
                throw StatePoolError.invalidCheckpointRestore("checkpoint page \(pid) is no longer live")
            }
            requiredReferences[pid, default: 0] += 1
        }
        for (pid, count) in requiredReferences {
            guard let meta = pages[pid], Int(meta.refCount) + count <= Int(UInt16.max) else {
                throw StatePoolError.invalidCheckpointRestore("refCount overflow for page \(pid)")
            }
        }
        guard (configuredGDPSpineAndSpecCount..<configuredGDPTotalSlots).contains(checkpoint.gdpCheckpointSlot),
              checkpointGDPInUse.contains(checkpoint.gdpCheckpointSlot),
              radixGDPCheckpoints[checkpoint.prefixHash] == checkpoint.gdpCheckpointSlot else {
            throw StatePoolError.invalidCheckpointRestore("GDP checkpoint slot is no longer owned")
        }

        var retainedPages: [Int] = []
        do {
            for pid in checkpoint.logicalPageIDs {
                try retainPageReferenceLocked(pid)
                retainedPages.append(pid)
            }
            try releaseSessionPagesLocked(targetSession)
            clearSessionRuntimeStateLocked(targetSession)
            sessionPages[targetSession] = checkpoint.logicalPageIDs
            sessionChainHashes[targetSession] = checkpoint.chainHashes
            sessionPartialTokens[targetSession] = checkpoint.partialTokens
            sessionTokenCount[targetSession] = checkpoint.tokenCount
            sessionActive[targetSession] = true
            if let base = stateAndKVBase {
                let dstSpine = sessionSpineSlots[targetSession]
                let src = base.advanced(
                    by: Self.gdpPoolOffset + checkpoint.gdpCheckpointSlot * Self.gdpFullModelSlotBytes
                )
                let dst = base.advanced(
                    by: Self.gdpPoolOffset + dstSpine * Self.gdpFullModelSlotBytes
                )
                memcpy(dst, src, Self.gdpFullModelSlotBytes)
            }
        } catch {
            for pid in retainedPages.reversed() {
                try? releasePageReferenceLocked(pid)
            }
            throw error
        }
    }

    /// Releases the checkpoint's KV references and one GDP-slot retain. The object
    /// becomes permanently released; active restored sessions keep their own CoW refs.
    public func releaseTokenPrefixCheckpoint(_ checkpoint: TokenPrefixCheckpoint) throws {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard checkpoint.ownerID == ObjectIdentifier(self) else {
            throw StatePoolError.checkpointOwnerMismatch(checkpoint.id.uuidString)
        }
        guard !checkpoint.released else {
            throw StatePoolError.checkpointReleased(checkpoint.id.uuidString)
        }
        for pid in checkpoint.logicalPageIDs {
            guard let meta = pages[pid], meta.refCount > 0, !deferredFreePages.contains(pid) else {
                throw StatePoolError.invalidCheckpointRestore("checkpoint page \(pid) is not releasable")
            }
        }
        guard (gdpCheckpointRetainCounts[checkpoint.gdpCheckpointSlot] ?? 0) > 0 else {
            throw StatePoolError.invalidCheckpointRestore("GDP retain count is not owned")
        }

        checkpoint.released = true
        var firstError: Error? = nil
        for pid in checkpoint.logicalPageIDs {
            do {
                try releasePageReferenceLocked(pid)
            } catch {
                if firstError == nil { firstError = error }
            }
        }
        releaseTokenGDSCheckpointRetainLocked(checkpoint)
        if let firstError { throw firstError }
    }

    // MARK: - Persistent Prefix Snapshot Export / Import

    /// Exports an aligned `64`-token prefix of `sessionID` from any RAM/disk tier.
    public func exportPrefixSnapshot(
        sessionID: Int,
        tokenCount: Int,
        prefixTokens: [Int]? = nil
    ) throws -> PrefixSnapshotPayload {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard sessionActive[sessionID] else { throw StatePoolError.sessionNotOpen(sessionID) }
        guard tokenCount > 0, tokenCount % Self.kvPageTokens == 0 else {
            throw StatePoolError.invalidPrefixRange("prefix snapshot requires aligned 64-token boundary")
        }
        let plan = try makeTokenPrefixPlanLocked(
            sessionID: sessionID,
            tokenCount: tokenCount,
            prefixTokens: prefixTokens
        )
        guard plan.partialTokens.isEmpty else {
            throw StatePoolError.invalidPrefixRange("prefix snapshot cannot contain a partial tail")
        }
        let pageIDs = plan.pageIDs
        guard pageIDs.count == tokenCount / Self.kvPageTokens else {
            throw StatePoolError.invalidPrefixRange("prefix snapshot page count mismatch")
        }
        let rowChunk = Self.kvPageTokens * Self.indexerRowBytes
        let indexerPageBytes = Self.sparseLayerCount * rowChunk
        var q8Pages: [Data] = []
        var indexerPages: [Data] = []
        q8Pages.reserveCapacity(pageIDs.count)
        indexerPages.reserveCapacity(pageIDs.count)
        for pid in pageIDs {
            guard let meta = pages[pid], meta.refCount > 0, !deferredFreePages.contains(pid),
                  meta.tokenFill == Self.kvPageTokens
            else {
                throw StatePoolError.corruptSessionState(sessionID)
            }
            var pageData = Data(count: Self.q8KVPageBytes)
            try pageData.withUnsafeMutableBytes { raw in
                guard let dst = raw.baseAddress else {
                    throw StatePoolError.stateInvariant("empty page export buffer")
                }
                switch meta.location {
                case .tier1IOGPU(let slot):
                    if let base = stateAndKVBase {
                        memcpy(
                            dst,
                            base.advanced(by: Self.tier1KVPoolOffset + slot * Self.q8KVPageBytes),
                            Self.q8KVPageBytes
                        )
                    }
                case .tier2PosixQ8(let slot):
                    if let posix = posixTier2KVBase {
                        memcpy(dst, posix.advanced(by: slot * V2Constants.pageSize), Self.q8KVPageBytes)
                    }
                case .tier2PosixQ4(let slot):
                    if let posix = posixTier2KVBase {
                        Self.unpackQ4PageToQ8(
                            srcQ4: posix.advanced(by: slot * V2Constants.pageSize),
                            dstQ8: dst
                        )
                    }
                case .tier3Disk(let slot, let isQ4):
                    guard loadDiskPageLocked(slot: slot, isQ4: isQ4, into: dst) else {
                        throw StatePoolError.diskIOFailure(
                            "export read page \(pid) slot \(slot) errno \(errno)"
                        )
                    }
                }
            }
            q8Pages.append(pageData)
            var idxData = Data(count: indexerPageBytes)
            if let base = stateAndKVBase {
                idxData.withUnsafeMutableBytes { raw in
                    guard let dst = raw.baseAddress else { return }
                    for layer in 0..<Self.sparseLayerCount {
                        let src = base.advanced(
                            by: Self.indexerPoolOffset
                                + layer * Self.maxWiredIndexerTokens * Self.indexerRowBytes
                                + meta.indexerBaseSlot * rowChunk
                        )
                        memcpy(dst.advanced(by: layer * rowChunk), src, rowChunk)
                    }
                }
            }
            indexerPages.append(idxData)
        }
        var gdpData = Data(count: Self.gdpFullModelSlotBytes)
        if let base = stateAndKVBase {
            let spine = sessionSpineSlots[sessionID]
            gdpData.withUnsafeMutableBytes { raw in
                guard let dst = raw.baseAddress else { return }
                memcpy(
                    dst,
                    base.advanced(by: Self.gdpPoolOffset + spine * Self.gdpFullModelSlotBytes),
                    Self.gdpFullModelSlotBytes
                )
            }
        }
        return PrefixSnapshotPayload(
            tokens: plan.prefixTokens,
            q8Pages: q8Pages,
            indexerPages: indexerPages,
            gdpState: gdpData
        )
    }

    /// Restores a previously exported aligned prefix into `sessionID`, overwriting
    /// that session's KV/indexer/GDP state. All pages are promoted to Tier-1 while
    /// their exact q8/indexer bytes are copied, then remain in the normal T1/T2/T3
    /// eviction hierarchy.
    public func restorePrefixSnapshot(
        into sessionID: Int,
        payload: PrefixSnapshotPayload
    ) throws {
        guard (0..<configuredMaxSessions).contains(sessionID) else {
            throw StatePoolError.invalidSession(sessionID)
        }
        let tokenCount = payload.tokens.count
        let pageCount = tokenCount / Self.kvPageTokens
        let rowChunk = Self.kvPageTokens * Self.indexerRowBytes
        let indexerPageBytes = Self.sparseLayerCount * rowChunk
        guard tokenCount > 0, tokenCount % Self.kvPageTokens == 0,
              payload.q8Pages.count == pageCount,
              payload.indexerPages.count == pageCount,
              payload.gdpState.count == Self.gdpFullModelSlotBytes,
              payload.q8Pages.allSatisfy({ $0.count == Self.q8KVPageBytes }),
              payload.indexerPages.allSatisfy({ $0.count == indexerPageBytes })
        else {
            throw StatePoolError.invalidCheckpointRestore("invalid prefix snapshot geometry")
        }

        os_unfair_lock_lock(&lock)
        guard sessionActive[sessionID] else {
            os_unfair_lock_unlock(&lock)
            throw StatePoolError.sessionNotOpen(sessionID)
        }
        try releaseSessionPagesLocked(sessionID)
        clearSessionRuntimeStateLocked(sessionID)
        os_unfair_lock_unlock(&lock)

        try appendTokens(sessionID: sessionID, tokens: payload.tokens)
        let view = sessionView(sessionID)
        guard view.logicalPageIDs.count == pageCount, view.tokenLength == tokenCount else {
            throw StatePoolError.corruptSessionState(sessionID)
        }

        // `appendTokens` may have reused full Radix-CoW pages shared with other
        // sessions (`radixIndex`). Writing snapshot payload bytes into a shared
        // page would corrupt those sessions, so clone every shared page first.
        var payloadPageIDs = view.logicalPageIDs
        os_unfair_lock_lock(&lock)
        do {
        for (index, pid) in payloadPageIDs.enumerated() {
            if var meta = pages[pid], meta.refCount > 0 {
                if meta.refCount > 1 {
                    let clonedID = try cloneLogicalPageLocked(pid)
                    meta.refCount &-= 1
                    pages[pid] = meta
                    tier1TopologyGeneration &+= 1
                    sessionPages[sessionID][index] = clonedID
                    payloadPageIDs[index] = clonedID
                }
            } else {
                throw StatePoolError.invalidPageID(pid)
            }
        }
        } catch {
            os_unfair_lock_unlock(&lock)
            throw error
        }
        os_unfair_lock_unlock(&lock)

        for (index, pid) in payloadPageIDs.enumerated() {
            _ = try ensurePagesInTier1IOGPU(
                logicalPageIDs: [pid],
                epoch: nil,
                activeGPUEpoch: 0
            )
            os_unfair_lock_lock(&lock)
            guard let meta = pages[pid],
                  case .tier1IOGPU(let slot) = meta.location
            else {
                os_unfair_lock_unlock(&lock)
                throw StatePoolError.corruptSessionState(pid)
            }
            if let base = stateAndKVBase {
                payload.q8Pages[index].withUnsafeBytes { raw in
                    guard let src = raw.baseAddress else { return }
                    memcpy(
                        base.advanced(by: Self.tier1KVPoolOffset + slot * Self.q8KVPageBytes),
                        src,
                        Self.q8KVPageBytes
                    )
                }
                payload.indexerPages[index].withUnsafeBytes { raw in
                    guard let src = raw.baseAddress else { return }
                    for layer in 0..<Self.sparseLayerCount {
                        memcpy(
                            base.advanced(
                                by: Self.indexerPoolOffset
                                    + layer * Self.maxWiredIndexerTokens * Self.indexerRowBytes
                                    + meta.indexerBaseSlot * rowChunk
                            ),
                            src.advanced(by: layer * rowChunk),
                            rowChunk
                        )
                    }
                }
            }
            accessTick &+= 1
            var updated = meta
            updated.lastAccessTick = accessTick
            pages[pid] = updated
            os_unfair_lock_unlock(&lock)
        }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        if let base = stateAndKVBase {
            let spine = sessionSpineSlots[sessionID]
            payload.gdpState.withUnsafeBytes { raw in
                guard let src = raw.baseAddress else { return }
                memcpy(
                    base.advanced(by: Self.gdpPoolOffset + spine * Self.gdpFullModelSlotBytes),
                    src,
                    Self.gdpFullModelSlotBytes
                )
            }
        }
    }

    /// Ensures the requested logical page IDs (e.g., top-`2,048` DSA Indexer selected pages) reside in Tier-1 `IOGPU`
    /// (`stateAndKVBuffer`) before GPU kernel dispatch, promoting any Tier-2 POSIX pages (`q8` `memcpy` or `q4 -> q8` unpack).
    public func ensurePagesInTier1IOGPU(
        logicalPageIDs: [Int],
        epoch: UInt64? = nil,
        activeGPUEpoch: UInt64 = 0
    ) throws -> [Int] {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        let pinnedSet = Set(logicalPageIDs)
        var t1Slots: [Int] = []
        var returnedSlots: Set<Int> = []
        t1Slots.reserveCapacity(logicalPageIDs.count)

        for pid in logicalPageIDs {
            guard pid >= 0 && pid < pages.count,
                  let initialMeta = pages[pid],
                  initialMeta.refCount > 0 && !deferredFreePages.contains(pid) else {
                throw StatePoolError.invalidPageID(pid)
            }
            accessTick &+= 1
            if case .tier1IOGPU(let existingSlot) = initialMeta.location {
                var meta = initialMeta
                meta.lastAccessTick = accessTick
                if let epoch { tier1PinEpoch[existingSlot] = max(tier1PinEpoch[existingSlot], epoch) }
                pages[pid] = meta
                if returnedSlots.insert(existingSlot).inserted { t1Slots.append(existingSlot) }
                continue
            }

            let dstT1 = try acquireTier1SlotDemotingVictimLocked(
                excluding: pinnedSet,
                epoch: epoch,
                activeGPUEpoch: activeGPUEpoch
            )
            // Acquisition may evict and compact Tier 2. Never use the pre-acquisition
            // q8/q4 location or free-list slot after that point.
            guard var meta = pages[pid],
                  meta.refCount > 0 && !deferredFreePages.contains(pid) else {
                throw StatePoolError.invalidPageID(pid)
            }
            switch meta.location {
            case .tier1IOGPU(_):
                throw StatePoolError.corruptSessionState(pid)
            case .tier2PosixQ8(let t2Slot):
                if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                    memcpy(
                        gpuBase.advanced(by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes),
                        posixBase.advanced(by: t2Slot * V2Constants.pageSize),
                        Self.q8KVPageBytes
                    )
                }
                freeTier2RangeLocked(t2Slot, count: Self.tier2Q8AddressPages)
                tier2Q8PageCount -= 1
            case .tier2PosixQ4(let t2Q4Slot):
                if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                    Self.unpackQ4PageToQ8(
                        srcQ4: posixBase.advanced(by: t2Q4Slot * V2Constants.pageSize),
                        dstQ8: gpuBase.advanced(by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes)
                    )
                }
                freeTier2RangeLocked(t2Q4Slot, count: Self.tier2Q4AddressPages)
                tier2Q4PageCount -= 1
            case .tier3Disk(let t3Slot, let isQ4):
                let dstPtr = stateAndKVBase?.advanced(
                    by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes
                )
                guard loadDiskPageLocked(slot: t3Slot, isQ4: isQ4, into: dstPtr) else {
                    freeTier1Slots.append(dstT1)
                    throw StatePoolError.diskIOFailure(
                        "read page \(pid) slot \(t3Slot) errno \(errno)"
                    )
                }
                guard !freeTier3Slots.contains(t3Slot),
                      freeTier3Slots.count < Self.tier3MaxPages else {
                    throw StatePoolError.stateInvariant("Tier-3 disk slot \(t3Slot) already free")
                }
                freeTier3Slots.append(t3Slot)
                tier3DiskPageCount -= 1
                tier3Loads &+= 1
                kvSSDReads &+= 1
            }
            meta.location = .tier1IOGPU(slot: dstT1)
            meta.lastAccessTick = accessTick
            tier1SlotOwner[dstT1] = pid
            tier1PinEpoch[dstT1] = epoch ?? 0
            pages[pid] = meta
            tier2Promotions &+= 1
            if returnedSlots.insert(dstT1).inserted { t1Slots.append(dstT1) }
        }
        return t1Slots
    }

    /// Ensures all `logicalPageIDs` reside in Tier-1 `IOGPU`, updates their pin epochs,
    /// and returns `(bindings, tier1TopologyGeneration)` in a single lock acquisition
    /// (`V3-IDEA-22`: halves `os_unfair_lock` acquisitions vs separate `ensure` + `describe`!).
    public func ensureAndDescribeTier1Pages(
        logicalPageIDs: [Int],
        epoch: UInt64? = nil,
        activeGPUEpoch: UInt64 = 0
    ) throws -> (bindings: [LogicalPageBinding], generation: UInt64) {
        _ = try ensurePagesInTier1IOGPU(
            logicalPageIDs: logicalPageIDs,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch
        )
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var out: [LogicalPageBinding] = []
        out.reserveCapacity(logicalPageIDs.count)
        for pid in logicalPageIDs {
            guard pid >= 0 && pid < pages.count,
                  let meta = pages[pid],
                  meta.refCount > 0 && !deferredFreePages.contains(pid) else {
                throw StatePoolError.invalidPageID(pid)
            }
            out.append(
                LogicalPageBinding(
                    logicalPageID: pid,
                    tokenFill: meta.tokenFill,
                    indexerBaseSlot: meta.indexerBaseSlot,
                    location: meta.location
                )
            )
        }
        return (out, tier1TopologyGeneration)
    }

    /// `O(pages)` fast path for `populateSelectedPrefixRows` (`<= 2,048` tokens, `V3-IDEA-22`):
    /// If `tier1TopologyGeneration == expectedGeneration`, verifies every page of `sessionID` is still
    /// resident in Tier-1 `IOGPU`, refreshes `lastAccessTick` + `tier1PinEpoch` under ONE lock without
    /// allocating `Set<Int>` or `[LogicalPageBinding]`, and returns the tail page's `(t1Slot, tokenFill)`.
    public func tryPinUnchangedTier1SessionPrefix(
        sessionID: Int,
        expectedGeneration: UInt64,
        expectedTokenLength: Int,
        epoch: UInt64
    ) -> (tailT1Slot: Int, tailTokenFill: Int)? {
        guard (0..<configuredMaxSessions).contains(sessionID) else { return nil }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard sessionActive[sessionID],
              tier1TopologyGeneration == expectedGeneration,
              sessionTokenCount[sessionID] == expectedTokenLength,
              expectedTokenLength > 0
        else { return nil }
        let pageIDs = sessionPages[sessionID]
        guard !pageIDs.isEmpty else { return nil }
        for pid in pageIDs {
            guard pid >= 0 && pid < pages.count,
                  let meta = pages[pid],
                  meta.refCount > 0 && !deferredFreePages.contains(pid),
                  case .tier1IOGPU(_) = meta.location
            else { return nil }
        }
        var lastSlot = -1
        var lastFill = 0
        for pid in pageIDs {
            var meta = pages[pid]!
            guard case .tier1IOGPU(let slot) = meta.location else { return nil }
            accessTick &+= 1
            meta.lastAccessTick = accessTick
            if epoch > tier1PinEpoch[slot] {
                tier1PinEpoch[slot] = epoch
            }
            pages[pid] = meta
            lastSlot = slot
            lastFill = meta.tokenFill
        }
        guard lastSlot >= 0, lastFill > 0 else { return nil }
        return (lastSlot, lastFill)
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
            let slot = freeSpecGDPSlots.removeLast()
            specGDPInUse.insert(slot)
            out.append(slot)
        }
        return out
    }

    public func releaseSpeculativeGDPSlots(_ slots: [Int]) {
        guard !slots.isEmpty else { return }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        precondition(Set(slots).count == slots.count, "duplicate GDP slot release")
        precondition(slots.allSatisfy {
            (0..<configuredGDPSpineAndSpecCount).contains($0)
                && specGDPInUse.contains($0)
                && !sessionSpineSlots.contains($0)
        }, "release of an unowned GDP slot")
        for slot in slots {
            specGDPInUse.remove(slot)
            freeSpecGDPSlots.append(slot)
        }
    }

    /// Lock-held implementation of GDP prefix checkpoint creation. The caller must
    /// hold `lock`; this avoids recursively acquiring it from token-prefix capture.
    private func saveGDSPrefixCheckpointLocked(prefixHash: UInt64, sourceSession: Int) throws -> Int {
        guard sessionActive[sourceSession] else { throw StatePoolError.sessionNotOpen(sourceSession) }
        if let existing = radixGDPCheckpoints[prefixHash] {
            // A direct save is an external GDP-checkpoint user. Token-prefix
            // checkpoints use separate retain counts and cannot be freed under it.
            externalGDSCheckpointSlots.insert(existing)
            return existing
        }
        let checkpointRange = configuredGDPSpineAndSpecCount..<configuredGDPTotalSlots
        guard let slot = checkpointRange.first(where: { !checkpointGDPInUse.contains($0) }) else {
            throw StatePoolError.outOfGDPSlots
        }
        if let base = stateAndKVBase {
            let srcSpine = sessionSpineSlots[sourceSession]
            let src = base.advanced(by: Self.gdpPoolOffset + srcSpine * Self.gdpFullModelSlotBytes)
            let dst = base.advanced(by: Self.gdpPoolOffset + slot * Self.gdpFullModelSlotBytes)
            memcpy(dst, src, Self.gdpFullModelSlotBytes)
        }
        checkpointGDPInUse.insert(slot)
        radixGDPCheckpoints[prefixHash] = slot
        gdpCheckpointRetainCounts[slot] = 0
        return slot
    }

    /// Saves one of the five wired Radix-prefix GDP checkpoints. Repeated saves of
    /// the same prefix return the existing O(1) checkpoint instead of copying again.
    @discardableResult
    public func saveGDSPrefixCheckpoint(prefixHash: UInt64, sourceSession: Int) throws -> Int {
        guard (0..<configuredMaxSessions).contains(sourceSession) else {
            throw StatePoolError.invalidSession(sourceSession)
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return try saveGDSPrefixCheckpointLocked(prefixHash: prefixHash, sourceSession: sourceSession)
    }

    public func gdsprefixCheckpointSlot(forPrefixHash prefixHash: UInt64) -> Int? {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return radixGDPCheckpoints[prefixHash]
    }

    public func releaseGDSPrefixCheckpoint(forPrefixHash prefixHash: UInt64) throws {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard let slot = radixGDPCheckpoints[prefixHash] else {
            throw StatePoolError.invalidCheckpointRestore("unknown GDP prefix checkpoint \(prefixHash)")
        }
        guard (gdpCheckpointRetainCounts[slot] ?? 0) == 0 else {
            throw StatePoolError.gdpCheckpointInUse(slot)
        }
        radixGDPCheckpoints.removeValue(forKey: prefixHash)
        checkpointGDPInUse.remove(slot)
        gdpCheckpointRetainCounts.removeValue(forKey: slot)
        tokenOwnedGDSCheckpointSlots.remove(slot)
        externalGDSCheckpointSlots.remove(slot)
    }

    public var physicalAllocatedTokens: Int {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return physicalAllocatedTokensLocked()
    }

    public var tier2LogicalPageCount: Int {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return tier2Q8PageCount + tier2Q4PageCount
    }

    public var tier2FreeAddressPages: Int {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return tier2FreeRanges.reduce(0) { $0 + $1.count }
    }

    /// Validates metadata, session chains, refcounts, and physical Tier-2 ranges.
    public func validateInvariants() throws {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard pages.count == pageTokens.count else {
            throw StatePoolError.stateInvariant("pages/pageTokens count mismatch")
        }
        var usedIndexerBlocks: Set<Int> = []
        var usedT2Ranges: [Range<Int>] = []
        var liveQ8 = 0
        var liveQ4 = 0
        var liveDisk = 0
        var liveDiskSlots: Set<Int> = []
        var liveT1Slots: Set<Int> = []
        for (pid, optionalMeta) in pages.enumerated() {
            guard let meta = optionalMeta else {
                guard pageTokens[pid] == nil else {
                    throw StatePoolError.stateInvariant("free page \(pid) retains tokens")
                }
                continue
            }
            guard let tokens = pageTokens[pid], tokens.count == meta.tokenFill,
                  (0...Self.kvPageTokens).contains(meta.tokenFill),
                  (0..<Self.maxPagesPerSession).contains(meta.indexerBaseSlot) else {
                throw StatePoolError.stateInvariant("invalid page metadata for \(pid)")
            }
            usedIndexerBlocks.insert(meta.indexerBaseSlot)
            if meta.refCount == 0 {
                guard deferredFreePages.contains(pid), case .tier1IOGPU(_) = meta.location else {
                    throw StatePoolError.stateInvariant("unexpected zero-ref page \(pid)")
                }
                continue
            }
            switch meta.location {
            case .tier1IOGPU(let slot):
                guard slot >= 0 && slot < Self.tier1KVPages,
                      tier1SlotOwner[slot] == pid,
                      liveT1Slots.insert(slot).inserted else {
                    throw StatePoolError.stateInvariant("T1 ownership mismatch for page \(pid)")
                }
            case .tier2PosixQ8(let start):
                let range = start..<(start + Self.tier2Q8AddressPages)
                guard start >= 0, range.upperBound <= Self.tier2AddressPageCount else {
                    throw StatePoolError.stateInvariant("q8 range out of bounds for page \(pid)")
                }
                for other in usedT2Ranges where range.overlaps(other) {
                    _ = other
                    throw StatePoolError.stateInvariant("overlapping q8 ranges for page \(pid)")
                }
                usedT2Ranges.append(range)
                liveQ8 += 1
            case .tier2PosixQ4(let start):
                let range = start..<(start + Self.tier2Q4AddressPages)
                guard start >= 0, range.upperBound <= Self.tier2AddressPageCount else {
                    throw StatePoolError.stateInvariant("q4 range out of bounds for page \(pid)")
                }
                for other in usedT2Ranges where range.overlaps(other) {
                    _ = other
                    throw StatePoolError.stateInvariant("overlapping q4 ranges for page \(pid)")
                }
                usedT2Ranges.append(range)
                liveQ4 += 1
            case .tier3Disk(let slot, _):
                guard slot >= 0 && slot < Self.tier3MaxPages,
                      liveDiskSlots.insert(slot).inserted else {
                    throw StatePoolError.stateInvariant("Tier-3 disk slot mismatch for page \(pid)")
                }
                liveDisk += 1
            }
        }
        guard liveQ8 == tier2Q8PageCount, liveQ4 == tier2Q4PageCount else {
            throw StatePoolError.stateInvariant("Tier-2 logical page counters mismatch")
        }
        guard liveDisk == tier3DiskPageCount else {
            throw StatePoolError.stateInvariant("Tier-3 disk page counter mismatch")
        }
        var freeDisk: Set<Int> = []
        for slot in freeTier3Slots {
            guard slot >= 0 && slot < Self.tier3MaxPages,
                  freeDisk.insert(slot).inserted,
                  !liveDiskSlots.contains(slot) else {
                throw StatePoolError.stateInvariant("invalid free Tier-3 disk slot \(slot)")
            }
        }
        if diskEnabled {
            guard freeDisk.count + liveDisk == Self.tier3MaxPages else {
                throw StatePoolError.stateInvariant("Tier-3 disk slot accounting mismatch")
            }
        } else {
            guard freeTier3Slots.isEmpty && liveDisk == 0 else {
                throw StatePoolError.stateInvariant("Tier-3 disk slots active while disk disabled")
            }
        }
        var freeT1: Set<Int> = []
        for slot in freeTier1Slots {
            guard slot >= 0 && slot < Self.tier1KVPages,
                  tier1SlotOwner[slot] < 0 && tier1PinEpoch[slot] == 0,
                  freeT1.insert(slot).inserted,
                  !liveT1Slots.contains(slot) else {
                throw StatePoolError.stateInvariant("invalid free T1 slot \(slot)")
            }
        }
        var freeIndexer: Set<Int> = []
        for block in freeIndexerBlocks {
            guard (0..<Self.maxPagesPerSession).contains(block),
                  freeIndexer.insert(block).inserted,
                  !usedIndexerBlocks.contains(block) else {
                throw StatePoolError.stateInvariant("invalid free indexer block \(block)")
            }
        }
        var previousEnd = 0
        for range in tier2FreeRanges {
            guard range.count > 0, range.start >= previousEnd,
                  range.start + range.count <= Self.tier2AddressPageCount else {
                throw StatePoolError.stateInvariant("invalid/free-overlapping Tier-2 range")
            }
            for used in usedT2Ranges where range.start < used.upperBound && used.lowerBound < range.start + range.count {
                _ = used
                throw StatePoolError.stateInvariant("free Tier-2 range overlaps a live page")
            }
            previousEnd = range.start + range.count
        }
        for (hash, pid) in radixIndex {
            guard pid >= 0 && pid < pages.count,
                  let meta = pages[pid],
                  meta.refCount > 0 && meta.tokenFill == Self.kvPageTokens,
                  meta.chunkHash == hash,
                  pageTokens[pid]?.count == Self.kvPageTokens else {
                throw StatePoolError.stateInvariant("stale Radix index entry")
            }
        }
        for session in 0..<configuredMaxSessions {
            let ids = sessionPages[session]
            guard ids.count == sessionChainHashes[session].count else {
                throw StatePoolError.stateInvariant("session page/hash count mismatch")
            }
            var tokenCount = 0
            for pid in ids {
                guard let meta = pages[pid], meta.refCount > 0 else {
                    throw StatePoolError.stateInvariant("session references a free page")
                }
                tokenCount += meta.tokenFill
            }
            guard tokenCount == sessionTokenCount[session] else {
                throw StatePoolError.stateInvariant("session token count mismatch")
            }
            let offset = tokenCount % Self.kvPageTokens
            if offset == 0 {
                guard sessionPartialTokens[session].isEmpty,
                      ids.isEmpty || pages[ids.last!]?.tokenFill == Self.kvPageTokens else {
                    throw StatePoolError.stateInvariant("aligned session has a partial tail")
                }
            } else {
                guard sessionPartialTokens[session].count == offset,
                      let last = ids.last,
                      pages[last]?.tokenFill == offset else {
                    throw StatePoolError.stateInvariant("partial session tail mismatch")
                }
            }
        }
    }

    public func sessionView(_ sessionID: Int) -> SessionKVView {
        precondition((0..<configuredMaxSessions).contains(sessionID), "invalid session slot \(sessionID)")
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return SessionKVView(
            sessionID: sessionID,
            tokenLength: sessionTokenCount[sessionID],
            logicalPageIDs: sessionPages[sessionID],
            spineGDPSlot: sessionSpineSlots[sessionID]
        )
    }

    // MARK: - Internal Locked Helpers

    private func makeTokenPrefixPlanLocked(
        sessionID: Int,
        tokenCount: Int,
        prefixTokens: [Int]?
    ) throws -> TokenPrefixPlan {
        guard tokenCount >= 0, tokenCount <= sessionTokenCount[sessionID] else {
            throw StatePoolError.invalidPrefixRange(
                "tokenCount=\(tokenCount), sessionTokens=\(sessionTokenCount[sessionID])"
            )
        }
        if let prefixTokens {
            guard tokenCount == prefixTokens.count else {
                throw StatePoolError.invalidPrefixRange("tokenCount does not match prefixTokens.count")
            }
        }
        let fullCount = tokenCount / Self.kvPageTokens
        let partialCount = tokenCount % Self.kvPageTokens
        guard fullCount <= sessionPages[sessionID].count else {
            throw StatePoolError.invalidPrefixRange("prefix exceeds session page table")
        }

        var pageIDs: [Int] = []
        var chainHashes: [UInt64] = []
        var currentTokens: [Int] = []
        for index in 0..<fullCount {
            let pid = sessionPages[sessionID][index]
            guard let meta = pages[pid],
                  meta.refCount > 0 && !deferredFreePages.contains(pid),
                  meta.tokenFill == Self.kvPageTokens,
                  let tokens = pageTokens[pid], tokens.count == Self.kvPageTokens,
                  let hash = meta.chunkHash else {
                throw StatePoolError.corruptSessionState(sessionID)
            }
            pageIDs.append(pid)
            chainHashes.append(hash)
            currentTokens.append(contentsOf: tokens)
        }

        var partialSourcePageID: Int? = nil
        var partialTokens: [Int] = []
        if partialCount > 0 {
            guard fullCount < sessionPages[sessionID].count else {
                throw StatePoolError.invalidPrefixRange("partial tail is missing")
            }
            let pid = sessionPages[sessionID][fullCount]
            guard let meta = pages[pid],
                  meta.refCount > 0 && !deferredFreePages.contains(pid),
                  meta.tokenFill >= partialCount,
                  let tokens = pageTokens[pid], tokens.count == meta.tokenFill else {
                throw StatePoolError.corruptSessionState(sessionID)
            }
            partialSourcePageID = pid
            partialTokens = Array(tokens.prefix(partialCount))
            currentTokens.append(contentsOf: partialTokens)
        }
        guard currentTokens.count == tokenCount else {
            throw StatePoolError.invalidPrefixRange("prefix token reconstruction mismatch")
        }
        if let prefixTokens {
            guard currentTokens == prefixTokens else {
                throw StatePoolError.prefixMismatch("supplied tokens do not match session \(sessionID)")
            }
        }
        let exactTokens = prefixTokens ?? currentTokens
        let parentHash = chainHashes.last ?? Self.radixSeedHash
        let prefixHash: UInt64
        if partialCount > 0 {
            prefixHash = Self.hashChunk64(parentHash: parentHash, tokens: partialTokens)
            // A partial tail stores its parent hash until it becomes full.
            chainHashes.append(parentHash)
        } else {
            prefixHash = chainHashes.last ?? 0
        }
        if let partialSourcePageID {
            pageIDs.append(partialSourcePageID)
        }
        let requiresPartialClone = partialSourcePageID.map {
            (pages[$0]?.tokenFill ?? 0) > partialCount
        } ?? false
        return TokenPrefixPlan(
            pageIDs: pageIDs,
            chainHashes: chainHashes,
            partialTokens: partialTokens,
            prefixTokens: exactTokens,
            prefixHash: prefixHash,
            partialSourcePageID: partialSourcePageID,
            requiresPartialClone: requiresPartialClone
        )
    }

    /// Clones a grown partial page and truncates only its logical view. Full shared
    /// prefix pages never take this path; the copy is limited to one partial tail.
    private func cloneLogicalPagePrefixLocked(_ sourcePageID: Int, tokenCount: Int) throws -> Int {
        guard tokenCount > 0 && tokenCount < Self.kvPageTokens,
              let sourceMeta = pages[sourcePageID],
              let sourceTokens = pageTokens[sourcePageID],
              tokenCount <= sourceMeta.tokenFill else {
            throw StatePoolError.invalidPrefixRange("invalid partial-tail clone range")
        }
        let newID = try cloneLogicalPageLocked(sourcePageID)
        guard var meta = pages[newID] else {
            throw StatePoolError.invalidPageID(newID)
        }
        meta.tokenFill = tokenCount
        meta.chunkHash = nil
        pages[newID] = meta
        pageTokens[newID] = Array(sourceTokens.prefix(tokenCount))
        return newID
    }

    private func retainPageReferenceLocked(_ pid: Int) throws {
        guard pid >= 0 && pid < pages.count,
              var meta = pages[pid],
              meta.refCount > 0 && !deferredFreePages.contains(pid) else {
            throw StatePoolError.invalidPageID(pid)
        }
        guard meta.refCount < UInt16.max else {
            throw StatePoolError.invalidCheckpointRestore("refCount overflow for page \(pid)")
        }
        accessTick &+= 1
        meta.refCount &+= 1
        meta.lastAccessTick = accessTick
        pages[pid] = meta
    }

    private func retainTokenGDSCheckpointLocked(
        prefixHash: UInt64,
        sourceSession: Int,
        isCurrentPrefix: Bool
    ) throws -> Int {
        if let slot = radixGDPCheckpoints[prefixHash] {
            let count = gdpCheckpointRetainCounts[slot] ?? 0
            guard count < Int.max else {
                throw StatePoolError.gdpCheckpointInUse(slot)
            }
            gdpCheckpointRetainCounts[slot] = count + 1
            return slot
        }
        guard isCurrentPrefix else {
            throw StatePoolError.missingGDSPrefixCheckpoint(prefixHash)
        }
        let slot = try saveGDSPrefixCheckpointLocked(prefixHash: prefixHash, sourceSession: sourceSession)
        tokenOwnedGDSCheckpointSlots.insert(slot)
        gdpCheckpointRetainCounts[slot] = 1
        return slot
    }

    private func releaseTokenGDSCheckpointRetainLocked(_ checkpoint: TokenPrefixCheckpoint) {
        let slot = checkpoint.gdpCheckpointSlot
        guard let count = gdpCheckpointRetainCounts[slot], count > 0 else { return }
        if count > 1 {
            gdpCheckpointRetainCounts[slot] = count - 1
            return
        }
        gdpCheckpointRetainCounts[slot] = 0
        tokenOwnedGDSCheckpointSlots.remove(slot)
        if !externalGDSCheckpointSlots.contains(slot),
           radixGDPCheckpoints[checkpoint.prefixHash] == slot {
            radixGDPCheckpoints.removeValue(forKey: checkpoint.prefixHash)
            checkpointGDPInUse.remove(slot)
            gdpCheckpointRetainCounts.removeValue(forKey: slot)
        }
    }

    private func allocateFreshLogicalPageLocked(
        tokenFill: Int,
        chunkHash: UInt64?,
        tokenIDs: [Int]? = nil,
        excluding: Set<Int> = []
    ) throws -> Int {
        let storedTokens = tokenIDs ?? Array(repeating: 0, count: tokenFill)
        precondition(storedTokens.count == tokenFill, "tokenIDs count must match tokenFill")
        guard let idxBlock = freeIndexerBlocks.popLast() else {
            throw StatePoolError.outOfKVPages(allocatedTokens: Self.maxWiredIndexerTokens)
        }
        do {
            let loc: PhysicalKVLocation
            if let t1 = freeTier1Slots.popLast() {
                loc = .tier1IOGPU(slot: t1)
            } else {
                let t1 = try acquireTier1SlotDemotingVictimLocked(excluding: excluding)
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
                pageTokens[reused] = storedTokens
                pid = reused
            } else {
                pid = pages.count
                pages.append(meta)
                pageTokens.append(storedTokens)
            }
            if case .tier1IOGPU(let t1Slot) = loc {
                tier1SlotOwner[t1Slot] = pid
                tier1PinEpoch[t1Slot] = 0
            }
            return pid
        } catch {
            freeIndexerBlocks.append(idxBlock)
            throw error
        }
    }

    private func cloneLogicalPageLocked(_ sourcePageID: Int) throws -> Int {
        guard let initialSourceMeta = pages[sourcePageID],
              let sourceTokens = pageTokens[sourcePageID] else {
            throw StatePoolError.invalidPageID(sourcePageID)
        }
        // The source is excluded from LRU demotion while the destination is allocated.
        let newID = try allocateFreshLogicalPageLocked(
            tokenFill: initialSourceMeta.tokenFill,
            chunkHash: nil,
            tokenIDs: sourceTokens,
            excluding: [sourcePageID]
        )
        // Allocation may compact Tier 2. Refresh both metadata values before copying.
        guard let dstMeta = pages[newID], case .tier1IOGPU(let dstT1) = dstMeta.location,
              let srcMeta = pages[sourcePageID] else {
            return newID
        }
        if let gpuBase = stateAndKVBase {
            let dstPtr = gpuBase.advanced(by: Self.tier1KVPoolOffset + dstT1 * Self.q8KVPageBytes)
            switch srcMeta.location {
            case .tier1IOGPU(let srcT1):
                memcpy(dstPtr, gpuBase.advanced(by: Self.tier1KVPoolOffset + srcT1 * Self.q8KVPageBytes), Self.q8KVPageBytes)
            case .tier2PosixQ8(let srcT2):
                if let posixBase = posixTier2KVBase {
                    memcpy(dstPtr, posixBase.advanced(by: srcT2 * V2Constants.pageSize), Self.q8KVPageBytes)
                }
            case .tier2PosixQ4(let srcQ4):
                if let posixBase = posixTier2KVBase {
                    Self.unpackQ4PageToQ8(srcQ4: posixBase.advanced(by: srcQ4 * V2Constants.pageSize), dstQ8: dstPtr)
                }
            case .tier3Disk(let srcSlot, let isQ4):
                guard loadDiskPageLocked(slot: srcSlot, isQ4: isQ4, into: dstPtr) else {
                    throw StatePoolError.diskIOFailure(
                        "clone read page \(sourcePageID) slot \(srcSlot) errno \(errno)"
                    )
                }
                kvSSDReads &+= 1
            }
            // Copy wired q8 DSA Indexer rows for the cloned partial page.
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

    private func acquireTier1SlotDemotingVictimLocked(
        excluding pinned: Set<Int>,
        epoch: UInt64? = nil,
        activeGPUEpoch: UInt64 = 0
    ) throws -> Int {
        if let free = freeTier1Slots.popLast() { return free }
        let activePages = activeKVPageIDsLocked()
        guard let anyVictim = selectTier1VictimLocked(
            excluding: pinned,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch,
            activePages: activePages,
            coldOnly: false
        ) else {
            throw StatePoolError.outOfKVPages(allocatedTokens: Self.tier1KVMaxTokens)
        }
        if anyVictim.pid < 0 { return anyVictim.slot }

        // Prefer a lossless q8 demotion whenever a contiguous 17-page range exists.
        if let q8Start = allocateTier2RangeLocked(count: Self.tier2Q8AddressPages) {
            guard demoteTier1VictimLocked(
                slot: anyVictim.slot,
                pid: anyVictim.pid,
                location: .tier2PosixQ8(slot: q8Start)
            ) else {
                freeTier2RangeLocked(q8Start, count: Self.tier2Q8AddressPages)
                throw StatePoolError.corruptSessionState(anyVictim.pid)
            }
            return anyVictim.slot
        }

        // Disk tier: when in-RAM q8 ranges are exhausted, spill the oldest cold full
        // Tier-2 page to `F_NOCACHE` SSD to keep the victim in hot RAM (lossless q8).
        if diskEnabled {
            if spillOldestTier2PageToDiskLocked(
                excluding: pinned, activePages: activePages
            ), let q8Start = allocateTier2RangeLocked(count: Self.tier2Q8AddressPages) {
                guard demoteTier1VictimLocked(
                    slot: anyVictim.slot,
                    pid: anyVictim.pid,
                    location: .tier2PosixQ8(slot: q8Start)
                ) else {
                    freeTier2RangeLocked(q8Start, count: Self.tier2Q8AddressPages)
                    throw StatePoolError.corruptSessionState(anyVictim.pid)
                }
                return anyVictim.slot
            }
            if let coldVictim = selectTier1VictimLocked(
                excluding: pinned,
                epoch: epoch,
                activeGPUEpoch: activeGPUEpoch,
                activePages: activePages,
                coldOnly: true
            ), coldVictim.pid >= 0,
               spillTier1VictimToDiskLocked(slot: coldVictim.slot, pid: coldVictim.pid) {
                return coldVictim.slot
            }
        }

        // If q8 space is exhausted, only a cold full interior page may be q4-demoted.
        // Active and partial-tail pages remain lossless q8 and are never compacted.
        guard let coldVictim = selectTier1VictimLocked(
            excluding: pinned,
            epoch: epoch,
            activeGPUEpoch: activeGPUEpoch,
            activePages: activePages,
            coldOnly: true
        ), coldVictim.pid >= 0 else {
            throw StatePoolError.outOfKVPages(allocatedTokens: Self.maxRAMKVTokensQ4)
        }
        let q4Start = try ensureTier2RangeLocked(count: Self.tier2Q4AddressPages, activePages: activePages)
        guard demoteTier1VictimLocked(
            slot: coldVictim.slot,
            pid: coldVictim.pid,
            location: .tier2PosixQ4(slot: q4Start)
        ) else {
            freeTier2RangeLocked(q4Start, count: Self.tier2Q4AddressPages)
            throw StatePoolError.corruptSessionState(coldVictim.pid)
        }
        return coldVictim.slot
    }

    private func selectTier1VictimLocked(
        excluding pinned: Set<Int>,
        epoch: UInt64?,
        activeGPUEpoch: UInt64,
        activePages: Set<Int>,
        coldOnly: Bool
    ) -> (slot: Int, pid: Int)? {
        var best: (slot: Int, pid: Int)? = nil
        var oldestTick = UInt64.max
        for slot in 0..<Self.tier1KVPages {
            let owner = tier1SlotOwner[slot]
            if owner < 0 { return (slot, -1) }
            if pinned.contains(owner) { continue }
            if tier1PinEpoch[slot] > 0 && (activeGPUEpoch == 0 || tier1PinEpoch[slot] >= activeGPUEpoch) { continue }
            if let epoch, tier1PinEpoch[slot] > 0, tier1PinEpoch[slot] >= epoch { continue }
            guard let meta = pages[owner], meta.refCount > 0 else { continue }
            if coldOnly && (meta.tokenFill != Self.kvPageTokens || activePages.contains(owner)) { continue }
            if meta.lastAccessTick < oldestTick {
                oldestTick = meta.lastAccessTick
                best = (slot, owner)
            }
        }
        return best
    }

    @discardableResult
    private func demoteTier1VictimLocked(
        slot: Int,
        pid: Int,
        location: PhysicalKVLocation
    ) -> Bool {
        guard let meta = pages[pid], case .tier1IOGPU(let ownerSlot) = meta.location, ownerSlot == slot else {
            return false
        }
        switch location {
        case .tier2PosixQ8(let start):
            if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                memcpy(
                    posixBase.advanced(by: start * V2Constants.pageSize),
                    gpuBase.advanced(by: Self.tier1KVPoolOffset + slot * Self.q8KVPageBytes),
                    Self.q8KVPageBytes
                )
            }
            tier2Q8PageCount += 1
        case .tier2PosixQ4(let start):
            if let gpuBase = stateAndKVBase, let posixBase = posixTier2KVBase {
                Self.packQ8PageToQ4(
                    srcQ8: gpuBase.advanced(by: Self.tier1KVPoolOffset + slot * Self.q8KVPageBytes),
                    dstQ4: posixBase.advanced(by: start * V2Constants.pageSize)
                )
            }
            tier2Q4PageCount += 1
            tier2Q4Compactions &+= 1
        case .tier1IOGPU(_), .tier3Disk(_, _):
            return false
        }
        var updated = meta
        updated.location = location
        pages[pid] = updated
        tier1SlotOwner[slot] = -1
        tier1PinEpoch[slot] = 0
        tier1TopologyGeneration &+= 1
        return true
    }

    // MARK: - Tier-3 F_NOCACHE Disk KV Page Store

    private func diskWritePageLocked(
        slot: Int,
        source: UnsafeRawPointer?,
        byteCount: Int
    ) -> Bool {
        guard diskFD >= 0, slot >= 0, slot < Self.tier3MaxPages else { return false }
        let offset = off_t(slot * Self.tier3PageStrideBytes)
        func writeAll(_ base: UnsafeRawPointer) -> Bool {
            var done = 0
            while done < byteCount {
                let n = Darwin.pwrite(
                    diskFD, base.advanced(by: done), byteCount - done, offset + off_t(done)
                )
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if n == 0 { return false }
                done += n
            }
            return true
        }
        if let source { return writeAll(source) }
        let zeros = [UInt8](repeating: 0, count: byteCount)
        return zeros.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            return writeAll(base)
        }
    }

    private func diskReadPageLocked(
        slot: Int,
        into destination: UnsafeMutableRawPointer?,
        byteCount: Int
    ) -> Bool {
        guard diskFD >= 0, slot >= 0, slot < Self.tier3MaxPages else { return false }
        let offset = off_t(slot * Self.tier3PageStrideBytes)
        func readAll(_ base: UnsafeMutableRawPointer) -> Bool {
            var done = 0
            while done < byteCount {
                let n = Darwin.pread(
                    diskFD, base.advanced(by: done), byteCount - done, offset + off_t(done)
                )
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if n == 0 { return false }
                done += n
            }
            return true
        }
        if let destination { return readAll(destination) }
        var scratch = [UInt8](repeating: 0, count: byteCount)
        return scratch.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return false }
            return readAll(base)
        }
    }

    private func loadDiskPageLocked(
        slot: Int,
        isQ4: Bool,
        into destination: UnsafeMutableRawPointer?
    ) -> Bool {
        if isQ4 {
            let q4Bytes = Self.q4KVPageBytes
            var temp = [UInt64](repeating: 0, count: (q4Bytes + 7) / 8)
            let ok = temp.withUnsafeMutableBytes { raw -> Bool in
                guard let base = raw.baseAddress else { return false }
                return diskReadPageLocked(slot: slot, into: base, byteCount: q4Bytes)
            }
            guard ok else { return false }
            if let destination {
                temp.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        Self.unpackQ4PageToQ8(srcQ4: base, dstQ8: destination)
                    }
                }
            }
            return true
        }
        return diskReadPageLocked(slot: slot, into: destination, byteCount: Self.q8KVPageBytes)
    }

    private func spillOldestTier2PageToDiskLocked(
        excluding pinned: Set<Int>,
        activePages: Set<Int>
    ) -> Bool {
        guard diskEnabled, let diskSlot = freeTier3Slots.popLast() else { return false }
        var bestPid = -1
        var bestTick = UInt64.max
        for (pid, optionalMeta) in pages.enumerated() {
            guard let meta = optionalMeta,
                  meta.refCount > 0,
                  meta.tokenFill == Self.kvPageTokens,
                  !pinned.contains(pid),
                  !activePages.contains(pid),
                  case .tier2PosixQ8(_) = meta.location else { continue }
            if meta.lastAccessTick < bestTick {
                bestTick = meta.lastAccessTick
                bestPid = pid
            }
        }
        guard bestPid >= 0,
              let meta = pages[bestPid],
              case .tier2PosixQ8(let start) = meta.location else {
            freeTier3Slots.append(diskSlot)
            return false
        }
        let srcPtr = posixTier2KVBase?.advanced(by: start * V2Constants.pageSize)
        guard diskWritePageLocked(
            slot: diskSlot, source: srcPtr, byteCount: Self.q8KVPageBytes
        ) else {
            freeTier3Slots.append(diskSlot)
            return false
        }
        freeTier2RangeLocked(start, count: Self.tier2Q8AddressPages)
        tier2Q8PageCount -= 1
        var updated = meta
        updated.location = .tier3Disk(slot: diskSlot, isQ4: false)
        pages[bestPid] = updated
        tier3DiskPageCount += 1
        kvSSDSpills &+= 1
        return true
    }

    private func spillTier1VictimToDiskLocked(slot: Int, pid: Int) -> Bool {
        guard diskEnabled, let diskSlot = freeTier3Slots.popLast() else { return false }
        guard let meta = pages[pid],
              meta.refCount > 0,
              meta.tokenFill == Self.kvPageTokens,
              case .tier1IOGPU(let ownerSlot) = meta.location,
              ownerSlot == slot else {
            freeTier3Slots.append(diskSlot)
            return false
        }
        let srcPtr = stateAndKVBase?.advanced(
            by: Self.tier1KVPoolOffset + slot * Self.q8KVPageBytes
        )
        guard diskWritePageLocked(
            slot: diskSlot, source: srcPtr, byteCount: Self.q8KVPageBytes
        ) else {
            freeTier3Slots.append(diskSlot)
            return false
        }
        var updated = meta
        updated.location = .tier3Disk(slot: diskSlot, isQ4: false)
        pages[pid] = updated
        tier1SlotOwner[slot] = -1
        tier1PinEpoch[slot] = 0
        tier1TopologyGeneration &+= 1
        tier3DiskPageCount += 1
        kvSSDSpills &+= 1
        return true
    }

    /// Best-fit allocation from coalesced 16-KiB free ranges.
    private func allocateTier2RangeLocked(count: Int) -> Int? {
        guard count > 0 else { return nil }
        var bestIndex: Int? = nil
        for (index, range) in tier2FreeRanges.enumerated() where range.count >= count {
            if let best = bestIndex, tier2FreeRanges[best].count <= range.count { continue }
            bestIndex = index
        }
        guard let index = bestIndex else { return nil }
        let range = tier2FreeRanges[index]
        let start = range.start
        let remaining = range.count - count
        if remaining == 0 {
            tier2FreeRanges.remove(at: index)
        } else {
            tier2FreeRanges[index] = (start: start + count, count: remaining)
        }
        return start
    }

    private func freeTier2RangeLocked(_ start: Int, count: Int) {
        precondition(start >= 0 && count > 0 && start + count <= Self.tier2AddressPageCount,
                     "invalid Tier-2 free range")
        tier2FreeRanges.append((start: start, count: count))
        tier2FreeRanges.sort { $0.start < $1.start }
        var merged: [(start: Int, count: Int)] = []
        for range in tier2FreeRanges {
            if !merged.isEmpty {
                let last = merged.count - 1
                let previousEnd = merged[last].start + merged[last].count
                precondition(range.start >= previousEnd, "overlapping Tier-2 free ranges")
                if range.start == previousEnd {
                    merged[last] = (
                        start: merged[last].start,
                        count: max(previousEnd, range.start + range.count) - merged[last].start
                    )
                    continue
                }
            }
            merged.append(range)
        }
        tier2FreeRanges = merged
    }

    /// Restores an exact range after a failed compaction destination allocation.
    private func reserveFreeTier2RangeLocked(_ start: Int, count: Int) {
        let end = start + count
        guard let index = tier2FreeRanges.firstIndex(where: {
            start >= $0.start && end <= $0.start + $0.count
        }) else {
            preconditionFailure("cannot restore Tier-2 range \(start)+\(count)")
        }
        let range = tier2FreeRanges[index]
        var replacements: [(start: Int, count: Int)] = []
        if range.start < start {
            replacements.append((start: range.start, count: start - range.start))
        }
        let rangeEnd = range.start + range.count
        if end < rangeEnd {
            replacements.append((start: end, count: rangeEnd - end))
        }
        tier2FreeRanges.replaceSubrange(index...index, with: replacements)
    }

    private func activeKVPageIDsLocked() -> Set<Int> {
        var active: Set<Int> = []
        for session in 0..<configuredMaxSessions where sessionActive[session] {
            let ids = sessionPages[session]
            for pid in ids.suffix(32) { active.insert(pid) } // top-2,048 tokens
            if let tail = ids.last, let meta = pages[tail], meta.tokenFill < Self.kvPageTokens {
                active.insert(tail)
            }
        }
        return active
    }

    /// Compacts one cold full q8 page into a newly allocated q4 range. The source
    /// is read into aligned storage before its range is released; failure restores it.
    @discardableResult
    private func compactColdTier2Q8PageLocked(_ pid: Int, activePages: Set<Int>) throws -> Bool {
        guard physicalAllocatedTokensLocked() > 38_000,
              let meta = pages[pid],
              meta.refCount > 0 && meta.tokenFill == Self.kvPageTokens,
              !activePages.contains(pid),
              case .tier2PosixQ8(let sourceSlot) = meta.location else {
            return false
        }
        var tempQ8 = [UInt64](repeating: 0, count: (Self.q8KVPageBytes + 7) / 8)
        var tempQ4 = [UInt64](repeating: 0, count: (Self.q4KVPageBytes + 7) / 8)
        if let posixBase = posixTier2KVBase {
            tempQ8.withUnsafeMutableBytes { q8Raw in
                memcpy(q8Raw.baseAddress!, posixBase.advanced(by: sourceSlot * V2Constants.pageSize), Self.q8KVPageBytes)
                tempQ4.withUnsafeMutableBytes { q4Raw in
                    Self.packQ8PageToQ4(srcQ8: q8Raw.baseAddress!, dstQ4: q4Raw.baseAddress!)
                }
            }
        }
        freeTier2RangeLocked(sourceSlot, count: Self.tier2Q8AddressPages)
        guard let destinationSlot = allocateTier2RangeLocked(count: Self.tier2Q4AddressPages) else {
            reserveFreeTier2RangeLocked(sourceSlot, count: Self.tier2Q8AddressPages)
            throw StatePoolError.outOfKVPages(allocatedTokens: Self.maxRAMKVTokensQ4)
        }
        if let posixBase = posixTier2KVBase {
            _ = tempQ4.withUnsafeBytes { raw in
                memcpy(
                    posixBase.advanced(by: destinationSlot * V2Constants.pageSize),
                    raw.baseAddress!,
                    Self.q4KVPageBytes
                )
            }
        }
        var updated = meta
        updated.location = .tier2PosixQ4(slot: destinationSlot)
        pages[pid] = updated
        tier2Q8PageCount -= 1
        tier2Q4PageCount += 1
        tier2Q4Compactions &+= 1
        return true
    }

    private func ensureTier2RangeLocked(count: Int, activePages: Set<Int>) throws -> Int {
        if let range = allocateTier2RangeLocked(count: count) { return range }
        var candidates: [(pid: Int, tick: UInt64)] = []
        for (pid, meta) in pages.enumerated() {
            guard let meta, meta.refCount > 0, meta.tokenFill == Self.kvPageTokens,
                  !activePages.contains(pid),
                  case .tier2PosixQ8(_) = meta.location else { continue }
            candidates.append((pid, meta.lastAccessTick))
        }
        candidates.sort {
            if $0.tick != $1.tick { return $0.tick < $1.tick }
            return $0.pid < $1.pid
        }
        for candidate in candidates {
            if try compactColdTier2Q8PageLocked(candidate.pid, activePages: activePages),
               let range = allocateTier2RangeLocked(count: count) {
                return range
            }
        }
        throw StatePoolError.outOfKVPages(allocatedTokens: Self.maxRAMKVTokensQ4)
    }

    private func physicalAllocatedTokensLocked() -> Int {
        var count = 0
        for meta in pages {
            if let meta, meta.refCount > 0 { count += meta.tokenFill }
        }
        return count
    }

    private func clearSessionRuntimeStateLocked(_ sessionID: Int) {
        sessionPartialTokens[sessionID].removeAll(keepingCapacity: true)
        if let base = stateAndKVBase {
            let spineSlot = sessionSpineSlots[sessionID]
            memset(
                base.advanced(by: Self.gdpPoolOffset + spineSlot * Self.gdpFullModelSlotBytes),
                0,
                Self.gdpFullModelSlotBytes
            )
            memset(
                base.advanced(by: Self.mtpSlotByteOffset(sessionID: sessionID, slotInSession: 0)),
                0,
                Self.mtpTotalSlotsPerSession * Self.mtpSlotBytes
            )
        }
    }

    private func releasePageReferenceLocked(_ pid: Int) throws {
        guard pid >= 0 && pid < pages.count, var meta = pages[pid], meta.refCount > 0 else {
            throw StatePoolError.invalidPageID(pid)
        }
        if meta.refCount > 1 {
            meta.refCount &-= 1
            pages[pid] = meta
            return
        }
        meta.refCount = 0
        if let h = meta.chunkHash, radixIndex[h] == pid {
            radixIndex.removeValue(forKey: h)
        }
        if case .tier1IOGPU(let slot) = meta.location, tier1PinEpoch[slot] > 0 {
            // Keep the physical slot and indexer block alive until the GPU lease ends.
            deferredFreePages.insert(pid)
            pages[pid] = meta
        } else {
            try finalizeFreePageLocked(pid, meta: meta)
        }
    }

    private func finalizeFreePageLocked(_ pid: Int, meta: LogicalPageMeta) throws {
        guard meta.refCount == 0 else { throw StatePoolError.invalidPageID(pid) }
        switch meta.location {
        case .tier1IOGPU(let slot):
            guard slot >= 0 && slot < Self.tier1KVPages,
                  tier1SlotOwner[slot] == pid,
                  tier1PinEpoch[slot] == 0 else {
                throw StatePoolError.invalidPageID(pid)
            }
            tier1SlotOwner[slot] = -1
            tier1PinEpoch[slot] = 0
            tier1TopologyGeneration &+= 1
            freeTier1Slots.append(slot)
        case .tier2PosixQ8(let slot):
            freeTier2RangeLocked(slot, count: Self.tier2Q8AddressPages)
            tier2Q8PageCount -= 1
        case .tier2PosixQ4(let slot):
            freeTier2RangeLocked(slot, count: Self.tier2Q4AddressPages)
            tier2Q4PageCount -= 1
        case .tier3Disk(let slot, _):
            guard slot >= 0 && slot < Self.tier3MaxPages,
                  !freeTier3Slots.contains(slot) else {
                throw StatePoolError.invalidPageID(pid)
            }
            freeTier3Slots.append(slot)
            tier3DiskPageCount -= 1
        }
        freeIndexerBlocks.append(meta.indexerBaseSlot)
        pages[pid] = nil
        pageTokens[pid] = nil
        freeLogicalIDs.append(pid)
        deferredFreePages.remove(pid)
    }

    private func releaseSessionPagesLocked(_ sessionID: Int) throws {
        tier1TopologyGeneration &+= 1
        for pid in sessionPages[sessionID] {
            try releasePageReferenceLocked(pid)
        }
        sessionPages[sessionID].removeAll(keepingCapacity: true)
        sessionChainHashes[sessionID].removeAll(keepingCapacity: true)
        sessionPartialTokens[sessionID].removeAll(keepingCapacity: true)
        sessionTokenCount[sessionID] = 0
    }

    /// Releases completed GPU leases and finalizes any pages whose last session
    /// reference was dropped while those leases were active.
    public func releaseTier1Leases(epoch: UInt64) throws {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        for slot in 0..<Self.tier1KVPages where tier1PinEpoch[slot] > 0 && tier1PinEpoch[slot] <= epoch {
            tier1PinEpoch[slot] = 0
        }
        for pid in Array(deferredFreePages) {
            guard let meta = pages[pid] else {
                deferredFreePages.remove(pid)
                continue
            }
            if case .tier1IOGPU(let slot) = meta.location, tier1PinEpoch[slot] == 0 {
                try finalizeFreePageLocked(pid, meta: meta)
            }
        }
    }

    // MARK: - Group-64 `q8 <-> q4` KV Page Conversion (`544 B <-> 288 B` per Row)

    private static func loadBF16(_ pointer: UnsafeRawPointer) -> UInt16 {
        UInt16(littleEndian: pointer.loadUnaligned(as: UInt16.self))
    }

    private static func storeBF16(_ pointer: UnsafeMutableRawPointer, _ value: UInt16) {
        pointer.storeBytes(of: value.littleEndian, as: UInt16.self)
    }

    private static func dequantizeValue(_ code: UInt8, scale: Float, bias: Float) -> Float {
        BF16.toFloat(BF16.fromFloat(Float(code) * scale + bias))
    }

    private static func affineQuantize(_ value: Float, bias: Float, scale: Float, maximum: Int) -> UInt8 {
        guard value.isFinite, bias.isFinite, scale.isFinite, scale > 0 else { return 0 }
        let inverse = 1.0 / scale
        let scaled = (value - bias) * inverse
        guard scaled.isFinite else { return 0 }
        let clamped = min(Float(maximum), max(0.0, scaled.rounded()))
        return UInt8(clamping: Int(clamped))
    }

    private static let useNEONQ4KVCodec: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_NEON_KV_Q4"] != "0"

    public static func packQ8PageToQ4(srcQ8: UnsafeRawPointer, dstQ4: UnsafeMutableRawPointer) {
        let groups = kvPageTokens * sparseLayerCount * 8
        if useNEONQ4KVCodec {
            ttddKVPackQ8ToQ4Groups(
                srcQ8.assumingMemoryBound(to: UInt8.self),
                dstQ4.assumingMemoryBound(to: UInt8.self),
                Int32(groups)
            )
            return
        }
        packQ8PageToQ4ScalarReference(srcQ8: srcQ8, dstQ4: dstQ4)
    }

    public static func packQ8PageToQ4ScalarReference(srcQ8: UnsafeRawPointer, dstQ4: UnsafeMutableRawPointer) {
        // Each 64-element Group-64 half-row is independently dequantized and
        // requantized with the same affine rules as NanoKVCompressionMode.q4Group64.
        let groups = kvPageTokens * sparseLayerCount * 8
        let src = srcQ8.assumingMemoryBound(to: UInt8.self)
        let dst = dstQ4.assumingMemoryBound(to: UInt8.self)
        for g in 0..<groups {
            let sGroup = src.advanced(by: g * 68)
            let dGroup = dst.advanced(by: g * 36)
            let scale8 = BF16.toFloat(loadBF16(sGroup.advanced(by: 64)))
            let bias8 = BF16.toFloat(loadBF16(sGroup.advanced(by: 66)))
            var minimum = Float.greatestFiniteMagnitude
            var maximum = -Float.greatestFiniteMagnitude
            var valid = scale8.isFinite && bias8.isFinite
            if valid {
                for i in 0..<64 {
                    let value = dequantizeValue(sGroup[i], scale: scale8, bias: bias8)
                    if !value.isFinite { valid = false; break }
                    minimum = min(minimum, value)
                    maximum = max(maximum, value)
                }
            }
            guard valid else {
                memset(dGroup, 0, 36)
                continue
            }
            let bias4 = BF16.fromFloat(minimum)
            let bias4F = BF16.toFloat(bias4)
            var scale4 = (maximum > bias4F) ? BF16.fromFloat((maximum - bias4F) / 15.0) : 0
            var scale4F = BF16.toFloat(scale4)
            if !scale4F.isFinite {
                scale4 = 0
                scale4F = 0
            }
            for pair in 0..<32 {
                let value0 = dequantizeValue(sGroup[pair * 2], scale: scale8, bias: bias8)
                let value1 = dequantizeValue(sGroup[pair * 2 + 1], scale: scale8, bias: bias8)
                let q0 = affineQuantize(value0, bias: bias4F, scale: scale4F, maximum: 15)
                let q1 = affineQuantize(value1, bias: bias4F, scale: scale4F, maximum: 15)
                dGroup[pair] = q0 | (q1 << 4)
            }
            storeBF16(dGroup.advanced(by: 32), scale4)
            storeBF16(dGroup.advanced(by: 34), bias4)
        }
    }

    public static func unpackQ4PageToQ8(srcQ4: UnsafeRawPointer, dstQ8: UnsafeMutableRawPointer) {
        let groups = kvPageTokens * sparseLayerCount * 8
        if useNEONQ4KVCodec {
            ttddKVUnpackQ4ToQ8Groups(
                srcQ4.assumingMemoryBound(to: UInt8.self),
                dstQ8.assumingMemoryBound(to: UInt8.self),
                Int32(groups)
            )
            return
        }
        unpackQ4PageToQ8ScalarReference(srcQ4: srcQ4, dstQ8: dstQ8)
    }

    public static func unpackQ4PageToQ8ScalarReference(srcQ4: UnsafeRawPointer, dstQ8: UnsafeMutableRawPointer) {
        let groups = kvPageTokens * sparseLayerCount * 8
        let src = srcQ4.assumingMemoryBound(to: UInt8.self)
        let dst = dstQ8.assumingMemoryBound(to: UInt8.self)
        for g in 0..<groups {
            let sGroup = src.advanced(by: g * 36)
            let dGroup = dst.advanced(by: g * 68)
            let scale4 = BF16.toFloat(loadBF16(sGroup.advanced(by: 32)))
            let bias4 = BF16.toFloat(loadBF16(sGroup.advanced(by: 34)))
            var minimum = Float.greatestFiniteMagnitude
            var maximum = -Float.greatestFiniteMagnitude
            var valid = scale4.isFinite && bias4.isFinite
            if valid {
                for pair in 0..<32 {
                    let packed = sGroup[pair]
                    let value0 = dequantizeValue(packed & 0x0F, scale: scale4, bias: bias4)
                    let value1 = dequantizeValue(packed >> 4, scale: scale4, bias: bias4)
                    if !value0.isFinite || !value1.isFinite { valid = false; break }
                    minimum = min(minimum, min(value0, value1))
                    maximum = max(maximum, max(value0, value1))
                }
            }
            guard valid else {
                memset(dGroup, 0, 68)
                continue
            }
            let bias8 = BF16.fromFloat(minimum)
            let bias8F = BF16.toFloat(bias8)
            var scale8 = (maximum > bias8F) ? BF16.fromFloat((maximum - bias8F) / 255.0) : 0
            var scale8F = BF16.toFloat(scale8)
            if !scale8F.isFinite {
                scale8 = 0
                scale8F = 0
            }
            for pair in 0..<32 {
                let packed = sGroup[pair]
                let value0 = dequantizeValue(packed & 0x0F, scale: scale4, bias: bias4)
                let value1 = dequantizeValue(packed >> 4, scale: scale4, bias: bias4)
                dGroup[pair * 2] = affineQuantize(value0, bias: bias8F, scale: scale8F, maximum: 255)
                dGroup[pair * 2 + 1] = affineQuantize(value1, bias: bias8F, scale: scale8F, maximum: 255)
            }
            storeBF16(dGroup.advanced(by: 64), scale8)
            storeBF16(dGroup.advanced(by: 66), bias8)
        }
    }

    // MARK: - XXH64 Radix chunk hashing

    private static let xxhP1: UInt64 = 0x9E37_79B1_85EB_CA87
    private static let xxhP2: UInt64 = 0xC2B2_AE3D_27D4_EB4F
    private static let xxhP3: UInt64 = 0x1656_67B1_9E37_79F9
    private static let xxhP4: UInt64 = 0x85EB_CA77_C2B2_AE63
    private static let xxhP5: UInt64 = 0x27D4_EB2F_1656_67C5

    @inline(__always)
    private static func rotateLeft(_ value: UInt64, _ amount: Int) -> UInt64 {
        (value << amount) | (value >> (64 - amount))
    }

    private static func xxhRound(_ accumulator: UInt64, _ input: UInt64) -> UInt64 {
        var value = accumulator &+ (input &* xxhP2)
        value = rotateLeft(value, 31)
        return value &* xxhP1
    }

    private static func xxhMerge(_ hash: UInt64, _ value: UInt64) -> UInt64 {
        var result = hash ^ xxhRound(0, value)
        result = result &* xxhP4
        result &+= xxhP1
        return result
    }

    private static func read64LE(_ base: UnsafeRawPointer, _ offset: Int) -> UInt64 {
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        var result: UInt64 = 0
        for i in 0..<8 {
            result |= UInt64(bytes[offset + i]) << (i * 8)
        }
        return result
    }

    private static func read32LE(_ base: UnsafeRawPointer, _ offset: Int) -> UInt32 {
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        var result: UInt32 = 0
        for i in 0..<4 {
            result |= UInt32(bytes[offset + i]) << (i * 8)
        }
        return result
    }

    /// Standard XXH64, including the 32-byte strip, 8/4/1-byte tails, and avalanche.
    private static func xxh64(_ base: UnsafeRawPointer, count: Int, seed: UInt64) -> UInt64 {
        precondition(count >= 0)
        var index = 0
        var hash: UInt64
        if count >= 32 {
            var v1 = seed &+ xxhP1 &+ xxhP2
            var v2 = seed &+ xxhP2
            var v3 = seed
            var v4 = seed &- xxhP1
            while index <= count - 32 {
                v1 = xxhRound(v1, read64LE(base, index))
                v2 = xxhRound(v2, read64LE(base, index + 8))
                v3 = xxhRound(v3, read64LE(base, index + 16))
                v4 = xxhRound(v4, read64LE(base, index + 24))
                index += 32
            }
            hash = rotateLeft(v1, 1) &+ rotateLeft(v2, 7) &+ rotateLeft(v3, 12) &+ rotateLeft(v4, 18)
            hash = xxhMerge(hash, v1)
            hash = xxhMerge(hash, v2)
            hash = xxhMerge(hash, v3)
            hash = xxhMerge(hash, v4)
        } else {
            hash = seed &+ xxhP5
        }
        hash &+= UInt64(count)

        while index <= count - 8 {
            let k1 = xxhRound(0, read64LE(base, index))
            hash ^= k1
            hash = rotateLeft(hash, 27) &* xxhP1
            hash &+= xxhP4
            index += 8
        }
        if index <= count - 4 {
            hash ^= UInt64(read32LE(base, index)) &* xxhP1
            hash = rotateLeft(hash, 23) &* xxhP2
            hash &+= xxhP3
            index += 4
        }
        while index < count {
            hash ^= UInt64(base.assumingMemoryBound(to: UInt8.self)[index]) &* xxhP5
            hash = rotateLeft(hash, 11) &* xxhP1
            index += 1
        }
        hash ^= hash >> 33
        hash &*= xxhP2
        hash ^= hash >> 29
        hash &*= xxhP3
        hash ^= hash >> 32
        return hash
    }

    static func hashChunk64<C: Collection>(parentHash: UInt64, tokens: C) -> UInt64 where C.Element == Int {
        var bytes = [UInt8](repeating: 0, count: tokens.count * 8)
        for (index, token) in tokens.enumerated() {
            let value = UInt64(bitPattern: Int64(token))
            for byte in 0..<8 {
                bytes[index * 8 + byte] = UInt8(truncatingIfNeeded: value >> (byte * 8))
            }
        }
        if bytes.isEmpty {
            var dummy: UInt8 = 0
            return withUnsafePointer(to: &dummy) { ptr in
                xxh64(ptr, count: 0, seed: parentHash)
            }
        }
        return bytes.withUnsafeBytes { raw in
            xxh64(raw.baseAddress!, count: raw.count, seed: parentHash)
        }
    }
}
