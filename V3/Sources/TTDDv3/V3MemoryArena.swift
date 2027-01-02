import Darwin
import Foundation
import Metal

/// Sealed `4,032.0 MiB` `IOGPU` (exact 4 `MTLBuffer`s in 1 `MTLResidencySet`) +
/// `784.0 MiB` symmetric unwired `16,384 B`-aligned POSIX memory arena (`V2-M1.1`).
///
/// Hard memory laws enforced by this class:
/// 1. Only the 4 fixed-size `MTLBuffer`s (`trunkBuffer`, `expertArenaBuffer`, `stateAndKVBuffer`, `scratchRingBuffer`)
///    are ever created or wired into `MTLResidencySet`.
/// 2. The 3 POSIX regions (`posixTier2Experts`, `posixTier2KV`, `posixTop16KEmbed`) are NEVER wrapped in
///    `device.makeBuffer(bytesNoCopy:...)` and NEVER attached to `MTLResidencySet` — keeping wired `IOGPU`
///    pinned at `4,032.0 MiB` (`< 4.4 GiB` macOS 8 GB cliff) with `swapouts_delta == 0`.
/// 3. Once `isSealed == true`, any call to `allocateGPU(...)` fails immediately via `preconditionFailure`.
public final class V2MemoryArena: @unchecked Sendable {
    public static let pageSize: Int = 16_384
    /// V3 all-adaptive Tier-1 runtime mode: exact all-MXFP4 default, explicit
    /// HOBBIT variant (`D`/`G`/`E`), or `TTDD_V3_ALL_HOBBIT=1`. No pinned
    /// MXFP4 region: the expert arena is one adaptive Tier-1 pool plus the
    /// unchanged `512` Variant-D MTP (`544 KiB`) slots.
    public static let v3AllHobbit = ProcessInfo.processInfo.environment["TTDD_V3_ALL_HOBBIT"] == "1"
        || V3VariantRuntime.isVariant || V3ExactMXFP4Runtime.enabled
    /// Fixed target Tier-1 byte budget inside `expertArenaBytes` after reserving `512` Variant-D MTP slots.
    /// Total wired bytes stay invariant; at the exact all-MXFP4 `816 KiB` slice size this
    /// yields `2,749` base slots (`3,090` with `341` borrowed MTP slots, `+23` from the single-slot
    /// MTP lm-head `scratchRingBuffer` compaction in `V3-IDEA-47b`/`36`) and the
    /// `ArenaProfile.shifted4160` shift adds its equivalent-slice count.
    public static let v3AllHobbitTier1BudgetBytes: Int = 2_297_298_944
    /// Adaptive Tier-1 target slots at the active variant slice size (`3,794` D / `3,486` G / `3,224` E).
    public static var v3AllHobbitAdaptiveTier1Slots: Int {
        v3AllHobbitTier1BudgetBytes / V2Constants.hobbitSliceBytes
    }
    /// Tier-2 -> Tier-1 shift slots equivalent to the `241` D slots of `.shifted4160`.
    public static var v3AllHobbitShiftExtraSlots: Int {
        (241 * V2Constants.hobbitDSliceBytes) / V2Constants.hobbitSliceBytes
    }
    /// Opt-in exact-mode MTP-slot borrowing: in K0-only operation the 285 MiB
    /// `mtp_experts_v2.bin` region is overlapped with extra Dynamic Tier-1 slots
    /// (`341` 816 KiB MXFP4 slices). Before MTP Block-40 is used, borrowed slots
    /// are invalidated and the MTP region is reloaded from `mtp_experts_v2.bin`.
    public static let v3ExactBorrowMTPSlots: Bool = {
        guard V3ExactMXFP4Runtime.enabled else { return false }
        return ProcessInfo.processInfo.environment["TTDD_V3_BORROW_MTP_SLOTS"] != "0"
    }()
    public static let v3MTPBorrowSlotCount: Int = {
        (V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitDSliceBytes) / V2Constants.hobbitSliceBytes
    }()
    /// Fixed `22.5 MiB` offset (`23,592,960 B`, cleanly above `wave1Scratch.endOffset = 23,298,048 B`)
    /// inside the `38.359 MiB` `scratchRingBuffer` holding ring-ready tagged publish words,
    /// split-MoE reduce scratch, and the single-wave CPU allreduce regions (`+1 MiB` latent / `+2 MiB` attn).
    public static let v3RingPublishOffset: Int = 23_592_960
    public static let v3AllHobbitSeedMode = ProcessInfo.processInfo.environment["TTDD_V3_ALL_HOBBIT_SEEDS"] ?? "warm"
    /// Optional extra exact-mode POSIX Tier-2 expert slots (default 0) for
    /// headroom experiments under the 5,040 MiB footprint gate.
    public static let v3T2ExtraSlots: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_T2_EXTRA_SLOTS"] ?? "") ?? 0
        return max(0, min(400, raw))
    }()
    public static func allHobbitSeedEntries(
        from hot: [V2NodeManifest.HotExpertSlotEntry]
    ) -> [V2NodeManifest.HotExpertSlotEntry] {
        if V3ExactMXFP4Runtime.enabled {
            // Exact MXFP4 T1 holds 2,726 base (`3,067` with MTP borrow) `816 KiB`
            // slots; default 0 seeds/layer leaves the entire T1 pool adaptive
            // (probe-optimal). Diagnostic override `TTDD_V3_EXACT_SEEDS_PER_LAYER`
            // can seed up to `min(96, adaptiveTier1Slots / 28)` per layer.
            let defaultCap = max(1, min(96, v3AllHobbitAdaptiveTier1Slots / V2Constants.moeBlockCount))
            let envCap = Int(ProcessInfo.processInfo.environment["TTDD_V3_EXACT_SEEDS_PER_LAYER"] ?? "")
            // Measured on exact-mode probes: a fully adaptive T1 pool (0 fixed seeds;
            // cold experts fit/T2-preload then adapt) beat 32-90 fixed seeds/layer.
            let perLayerCap = max(0, min(defaultCap, envCap ?? 0))
            var used = [Int](repeating: 0, count: V2Constants.moeBlockCount)
            var out: [V2NodeManifest.HotExpertSlotEntry] = []
            out.reserveCapacity(perLayerCap * V2Constants.moeBlockCount)
            for e in hot where (0..<V2Constants.moeBlockCount).contains(e.moeOrdinal) {
                if used[e.moeOrdinal] < perLayerCap {
                    used[e.moeOrdinal] += 1
                    out.append(e)
                }
            }
            return out
        }
        switch v3AllHobbitSeedMode {
        case "0", "none": return []
        case "all": return hot
        default: return hot.filter { !$0.isMXFP4 } // legacy warm HOBBIT set (1,216 across all layers)
        }
    }

    // Exact 4 IOGPU MTLBuffers (sum = 4,227,891,200 B = 4,032.03125 MiB)
    public static let trunkBytes: Int       = 1_297_760_256 // 1,237.734 MiB (aligned trunk+codebooks; reclaimed 36.36 MiB tail)
    public static let expertArenaBytes: Int = 2_583_166_976 // 2,463.516 MiB (reclaimed wired bytes -> +220 exact T1 slots)
    public static let stateAndKVBytes: Int  =   306_741_248 //   292.531 MiB (37 GDP slots + 82 T1 KV + 66 FP8 Indexer + 2.8 MTP KV + meta)
    public static let scratchRingBytes: Int =    40_222_720 //    38.359 MiB (2,455 * 16,384 B; compact 2-wave + publish + single-slot MTP lm-head)

    // Exact 3 Unwired Symmetric POSIX Buffers (sum = 822,083,584 B = 784.000 MiB)
    public static let posixTier2ExpertBytes: Int = 668_467_200 // 637.500 MiB (1,200 * 557,056 B)
    public static let posixTier2KVBytes: Int     = 100_139_008 //  95.500 MiB (360 mixed q8/q4 pages or 679 all-q4 pages)
    public static let posixTop16KEmbedBytes: Int =  53_477_376 //  51.000 MiB (embed_top16k_q8.bin on ALL 4 ranks)

    public static let totalWiredBytes: Int = trunkBytes + expertArenaBytes + stateAndKVBytes + scratchRingBytes
    public static let totalPOSIXBytes: Int = posixTier2ExpertBytes + posixTier2KVBytes + posixTop16KEmbedBytes

    /// Optional `V2-M5.5` (`#24`) `+128.03125 MiB` (`+241` `HOBBIT-2D32` `544 KiB` slots) Tier-2 -> Tier-1 `IOGPU` shift profile.
    /// Keeps total RAM (`wired + POSIX`) strictly invariant at `5,049,974,784 B` (`4,816.03125 MiB` arena / `<= 5,040 MiB` footprint)
    /// while staying `63.97 MiB` below the live `iogpu.wired_lwm_mb = 4,224` collector watermark.
    public enum ArenaProfile: String, Equatable, Sendable {
        case baseline4032  = "baseline-4032"
        case shifted4160   = "shifted-4160"
        case sessions44032 = "sessions4-4032"

        /// Extra `816 KiB` (`V2Constants.hobbitSliceBytes`) T1 slots transferred from
        /// unused `S=5..16` GDP spine/spec slots (`37 -> 15` GDP slots = `89,407,488 B` = `107 * 835,584 B`)
        /// inside `stateAndKVBuffer` to `expertArenaBuffer` at invariant `totalWiredBytes`.
        public static var sessions4ExtraBytes: Int {
            let saved = V2MemoryArena.stateAndKVBytes - (157_827_072 + 15 * 3_956_736) // 89,563,136 B
            let slots = saved / V2Constants.hobbitSliceBytes
            return slots * V2Constants.hobbitSliceBytes
        }

        public var sessions4ExtraSlots: Int {
            self == .sessions44032 ? (Self.sessions4ExtraBytes / V2Constants.hobbitSliceBytes) : 0
        }

        public var stateAndKVBytes: Int {
            self == .sessions44032
                ? (V2MemoryArena.stateAndKVBytes - Self.sessions4ExtraBytes)
                : V2MemoryArena.stateAndKVBytes
        }

        public var maxSessions: Int {
            self == .sessions44032 ? 4 : 16
        }

        public var dynamicTier1HobbitSlots: Int {
            switch self {
            case .baseline4032:  return V2Constants.dynamicTier1HobbitSlots // 370
            case .shifted4160:   return V2Constants.dynamicTier1HobbitSlots + 241 // 611
            case .sessions44032: return V2Constants.dynamicTier1HobbitSlots + sessions4ExtraSlots
            }
        }

        public var tier2PosixExpertSlots: Int {
            if V2MemoryArena.v3AllHobbit {
                let base = V2MemoryArena.posixTier2ExpertBytes / V2Constants.hobbitSliceBytes
                    + V2MemoryArena.v3T2ExtraSlots
                return self == .shifted4160 ? base - V2MemoryArena.v3AllHobbitShiftExtraSlots : base
            }
            switch self {
            case .baseline4032, .sessions44032: return V2Constants.tier2PosixExpertSlots // 1,200
            case .shifted4160:                  return V2Constants.tier2PosixExpertSlots - 241 // 959
            }
        }

        public var baseAdaptiveTier1HobbitSlots: Int {
            if V2MemoryArena.v3AllHobbit {
                return V2MemoryArena.v3AllHobbitAdaptiveTier1Slots
                    + (self == .shifted4160 ? V2MemoryArena.v3AllHobbitShiftExtraSlots : 0)
                    + sessions4ExtraSlots
            }
            return V2Constants.pinnedWarmHobbitSlots + dynamicTier1HobbitSlots
        }

        public var adaptiveTier1HobbitSlots: Int {
            let base = baseAdaptiveTier1HobbitSlots
            if V2MemoryArena.v3AllHobbit && V2MemoryArena.v3ExactBorrowMTPSlots
                && (self == .baseline4032 || self == .sessions44032) {
                return base + V2MemoryArena.v3MTPBorrowSlotCount
            }
            return base
        }

        public var expertArenaBytes: Int {
            if V2MemoryArena.v3AllHobbit {
                return V2Constants.arenaHeaderBytes
                    + baseAdaptiveTier1HobbitSlots * V2Constants.hobbitSliceBytes
                    + V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitDSliceBytes
            }
            return V2Constants.arenaHeaderBytes
                + V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes
                + (V2Constants.pinnedWarmHobbitSlots + dynamicTier1HobbitSlots + V2Constants.pinnedMTPHobbitSlots)
                * V2Constants.hobbitDSliceBytes
        }

        public var posixTier2ExpertBytes: Int {
            tier2PosixExpertSlots * V2Constants.hobbitSliceBytes
        }

        public var totalWiredBytes: Int {
            V2MemoryArena.trunkBytes + expertArenaBytes + stateAndKVBytes + V2MemoryArena.scratchRingBytes
        }

        public var totalPOSIXBytes: Int {
            posixTier2ExpertBytes + V2MemoryArena.posixTier2KVBytes + V2MemoryArena.posixTop16KEmbedBytes
        }

        public var maxAllowedIOGPUMiB: Double {
            switch self {
            case .baseline4032, .sessions44032: return 4_036.0
            case .shifted4160:                  return 4_164.0
            }
        }
    }

    public struct IOGPUWatermarkStatus: Equatable, Sendable {
        public let wiredLimitMB: Int
        public let wiredLWMMB: Int
        public let recommendedMaxWorkingSetMiB: Double
        public let qualifiesFor4160Shift: Bool
    }

    /// Reads `iogpu.wired_limit_mb`, `iogpu.wired_lwm_mb`, and `device.recommendedMaxWorkingSetSize` (`V2-M5.5`).
    public static func inspectIOGPUWatermarks(device: MTLDevice) -> IOGPUWatermarkStatus {
        func readSysctlInt(_ name: String) -> Int {
            var val32: Int32 = 0
            var size = MemoryLayout<Int32>.size
            if sysctlbyname(name, &val32, &size, nil, 0) == 0, size == MemoryLayout<Int32>.size {
                return Int(val32)
            }
            var val64: Int64 = 0
            var size64 = MemoryLayout<Int64>.size
            if sysctlbyname(name, &val64, &size64, nil, 0) == 0 {
                return Int(val64)
            }
            return 0
        }
        let limitMB = readSysctlInt("iogpu.wired_limit_mb")
        let lwmMB = readSysctlInt("iogpu.wired_lwm_mb")
        let recMiB = Double(device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0)
        let ok = (limitMB >= 4_480) && (lwmMB >= 4_224) && (recMiB >= 4_400.0)
        return IOGPUWatermarkStatus(
            wiredLimitMB: limitMB,
            wiredLWMMB: lwmMB,
            recommendedMaxWorkingSetMiB: recMiB,
            qualifiesFor4160Shift: ok
        )
    }

    // `expertArenaBuffer` region offsets
    public static let arenaHeaderOffset: Int      = 0
    public static let pinnedMXFP4Offset: Int      = V2Constants.arenaHeaderBytes // 65,536
    public static let pinnedWarmHobbitOffset: Int = pinnedMXFP4Offset + V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes // 1,230,045,184
    public static let dynamicTier1Offset: Int     = pinnedWarmHobbitOffset + V2Constants.pinnedWarmHobbitSlots * V2Constants.hobbitDSliceBytes // 1,907,425,280
    public static let pinnedMTPHobbitOffset: Int  = dynamicTier1Offset + V2Constants.dynamicTier1HobbitSlots * V2Constants.hobbitDSliceBytes // 2,113,536,000

    public enum ArenaError: Error, CustomStringConvertible, Sendable {
        case allocationFailed(String)
        case residencySetFailed(String)
        case artifactLoadFailed(String)
        case telemetryFailed(String)
        case watermarkPreflightFailed(String)

        public var description: String {
            switch self {
            case .allocationFailed(let s): return "V2MemoryArena allocation failed: \(s)"
            case .residencySetFailed(let s): return "V2MemoryArena residencySet failed: \(s)"
            case .artifactLoadFailed(let s): return "V2MemoryArena artifact load failed: \(s)"
            case .telemetryFailed(let s): return "V2MemoryArena telemetry failed: \(s)"
            case .watermarkPreflightFailed(let s): return "V2MemoryArena IOGPU watermark preflight failed: \(s)"
            }
        }
    }

    public let device: MTLDevice
    public let profile: ArenaProfile
    public let trunkBuffer: MTLBuffer
    public let expertArenaBuffer: MTLBuffer
    public let stateAndKVBuffer: MTLBuffer
    public let scratchRingBuffer: MTLBuffer
    public let residencySet: MTLResidencySet

    public let posixTier2Experts: UnsafeMutableRawPointer
    public let posixTier2KV: UnsafeMutableRawPointer
    public let posixTop16KEmbed: UnsafeMutableRawPointer

    public var dynamicTier1HobbitSlots: Int { profile.dynamicTier1HobbitSlots }
    public var tier2PosixExpertSlots: Int { profile.tier2PosixExpertSlots }
    /// V3 adaptive Tier-1 pool: the 1,216 warm HOBBIT slots formerly pinned in
    /// `pinnedWarmHobbitOffset` are coalesced with the dynamic pool into one
    /// runtime-managed LRU/S3-FIFO region (`1,586` baseline / `1,827` shifted).
    public var adaptiveTier1HobbitSlots: Int {
        profile.adaptiveTier1HobbitSlots
    }
    public static let adaptiveTier1Offset: Int = v3AllHobbit ? V2Constants.arenaHeaderBytes : pinnedWarmHobbitOffset
    public var pinnedMTPHobbitBufferOffset: Int {
        Self.adaptiveTier1Offset + profile.baseAdaptiveTier1HobbitSlots * V2Constants.hobbitSliceBytes
    }

    public private(set) var isSealed: Bool = false
    public private(set) var trunkLoadedBytes: Int = 0
    public private(set) var codebooksOffsetInTrunk: Int = 0
    /// True once `mtp_experts_v2.bin` has been loaded into the pinned MTP arena region
    /// (lazily on first Tree-MTP/Block-40 use; exact K0 borrow mode may overwrite it).
    public private(set) var mtpExpertsLoaded: Bool = false
    /// Read-only `mmap` view of `mtp_experts_v2.bin` (`272 MiB` unwired file-backed pages)
    /// used by `V3-IDEA-29` active-expert MTP staging so only `32` `544 KiB` HOBBIT-D slots
    /// (`17 MiB` = `21` MXFP4 T1 slots instead of `341`) are reserved during `Tree-MTP`.
    public private(set) var mtpExpertsMappedBase: UnsafeRawPointer? = nil
    public private(set) var mtpExpertsMappedBytes: Int = 0
    private var mtpExpertsMappedFD: Int32 = -1

    /// Allocates, populates (when `v2NodeDirectory` is supplied), wires the 4 `MTLBuffer`s via `MTLResidencySet`,
    /// touches all POSIX pages, and permanently seals the arena.
    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue? = nil,
        v2NodeDirectory: URL? = nil,
        profile: ArenaProfile = .baseline4032
    ) throws {
        if profile == .shifted4160 {
            let wm = Self.inspectIOGPUWatermarks(device: device)
            guard wm.qualifiesFor4160Shift else {
                throw ArenaError.watermarkPreflightFailed(
                    "shifted-4160 requires iogpu.wired_limit_mb>=4480 & wired_lwm_mb>=4224, got limit=\(wm.wiredLimitMB) lwm=\(wm.wiredLWMMB) rec=\(String(format: "%.1f", wm.recommendedMaxWorkingSetMiB)) MiB"
                )
            }
        }
        // Decode and validate the manifest before committing several GiB of arena memory.
        let manifest: V2NodeManifest?
        if let v2NodeDirectory {
            manifest = try Self.readAndValidateManifest(v2NodeDirectory)
        } else {
            manifest = nil
        }
        self.device = device
        self.profile = profile
        let expBytes = profile.expertArenaBytes
        let stateBytes = profile.stateAndKVBytes
        let t2ExpBytes = profile.posixTier2ExpertBytes

        guard let trunk = device.makeBuffer(length: Self.trunkBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("trunkBuffer (\(Self.trunkBytes) B)")
        }
        guard let experts = device.makeBuffer(length: expBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("expertArenaBuffer (\(expBytes) B)")
        }
        guard let stateKV = device.makeBuffer(length: stateBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("stateAndKVBuffer (\(stateBytes) B)")
        }
        guard let scratch = device.makeBuffer(length: Self.scratchRingBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("scratchRingBuffer (\(Self.scratchRingBytes) B)")
        }

        trunk.label = "ttdd.v2.trunk"
        experts.label = "ttdd.v2.expertArena"
        stateKV.label = "ttdd.v2.stateAndKV"
        scratch.label = "ttdd.v2.scratchRing"

        var pT2E: UnsafeMutableRawPointer?
        var pT2K: UnsafeMutableRawPointer?
        var pTop16: UnsafeMutableRawPointer?
        guard posix_memalign(&pT2E, Self.pageSize, t2ExpBytes) == 0, let pT2E else {
            throw ArenaError.allocationFailed("posixTier2Experts (\(t2ExpBytes) B)")
        }
        guard posix_memalign(&pT2K, Self.pageSize, Self.posixTier2KVBytes) == 0, let pT2K else {
            free(pT2E)
            throw ArenaError.allocationFailed("posixTier2KV (\(Self.posixTier2KVBytes) B)")
        }
        guard posix_memalign(&pTop16, Self.pageSize, Self.posixTop16KEmbedBytes) == 0, let pTop16 else {
            free(pT2E); free(pT2K)
            throw ArenaError.allocationFailed("posixTop16KEmbed (\(Self.posixTop16KEmbedBytes) B)")
        }

        self.trunkBuffer = trunk
        self.expertArenaBuffer = experts
        self.stateAndKVBuffer = stateKV
        self.scratchRingBuffer = scratch
        self.posixTier2Experts = pT2E
        self.posixTier2KV = pT2K
        self.posixTop16KEmbed = pTop16

        // Fault every 16 KiB page deterministically before sealing so runtime inference takes 0 minor VM faults.
        Self.touchPages(trunk.contents(), byteCount: Self.trunkBytes)
        Self.touchPages(experts.contents(), byteCount: expBytes)
        Self.touchPages(stateKV.contents(), byteCount: stateBytes)
        Self.touchPages(scratch.contents(), byteCount: Self.scratchRingBytes)
        Self.touchPages(pT2E, byteCount: t2ExpBytes)
        Self.touchPages(pT2K, byteCount: Self.posixTier2KVBytes)
        Self.touchPages(pTop16, byteCount: Self.posixTop16KEmbedBytes)

        let mtpHobbitOffset = Self.adaptiveTier1Offset + profile.baseAdaptiveTier1HobbitSlots * V2Constants.hobbitSliceBytes
        let seededTier1Slots = Self.v3AllHobbit
            ? Self.allHobbitSeedEntries(from: manifest?.hotExpertSlots ?? []).count
            : V2Constants.pinnedWarmHobbitSlots

        // Populate V2ArenaHeader (64 KiB)
        Self.writeArenaHeader(
            into: experts.contents(),
            dynamicSlots: Self.v3AllHobbit ? profile.adaptiveTier1HobbitSlots : profile.dynamicTier1HobbitSlots,
            mxfp4Slots: Self.v3AllHobbit ? 0 : V2Constants.pinnedMXFP4Slots,
            warmSlots: Self.v3AllHobbit ? 0 : V2Constants.pinnedWarmHobbitSlots
        )

        // Load packed V2 artifacts if a node directory was provided
        if let dir = v2NodeDirectory, let manifest {
            do {
                let loaded = try Self.populateFromArtifacts(
                    nodeDir: dir,
                    manifest: manifest,
                    trunkPtr: trunk.contents(),
                    expertsPtr: experts.contents(),
                    top16KPtr: pTop16,
                    mtpHobbitOffset: mtpHobbitOffset
                )
                self.trunkLoadedBytes = loaded.trunkBytes
                self.codebooksOffsetInTrunk = loaded.codebooksOffset
            } catch {
                free(pT2E); free(pT2K); free(pTop16)
                throw error
            }
        }

        // Attach ONLY the 4 MTLBuffers to a single MTLResidencySet and wire them
        let desc = MTLResidencySetDescriptor()
        desc.label = profile == .shifted4160 ? "ttdd.v2.iogpu4160" : "ttdd.v2.iogpu4032"
        desc.initialCapacity = 4
        let rSet: MTLResidencySet
        do {
            rSet = try device.makeResidencySet(descriptor: desc)
        } catch {
            free(pT2E); free(pT2K); free(pTop16)
            throw ArenaError.residencySetFailed("\(error)")
        }
        rSet.addAllocation(trunk)
        rSet.addAllocation(experts)
        rSet.addAllocation(stateKV)
        rSet.addAllocation(scratch)
        if let commandQueue {
            commandQueue.addResidencySet(rSet)
        }
        rSet.requestResidency()
        rSet.commit()
        self.residencySet = rSet

        let freeTier1Start = Self.adaptiveTier1Offset + seededTier1Slots * V2Constants.hobbitSliceBytes
        let freeTier1Bytes = max(0, profile.adaptiveTier1HobbitSlots - seededTier1Slots) * V2Constants.hobbitSliceBytes
        memset(
            experts.contents().advanced(by: freeTier1Start),
            0,
            freeTier1Bytes
        )
        memset(stateKV.contents(), 0, stateBytes)
        memset(scratch.contents(), 0, Self.scratchRingBytes)
        memset(pT2E, 0, t2ExpBytes)

        // Force-map GPU IOMMU page tables across all 4 `MTLBuffer` allocations (`trunkBuffer`, `expertArenaBuffer`,
        // `stateAndKVBuffer`, `scratchRingBuffer`) before sealing so the first real forward / MTP hop pays `0` GPU PTE faults!
        if let commandQueue, let warmCB = commandQueue.makeCommandBuffer() {
            if let blit = warmCB.makeBlitCommandEncoder() {
                blit.fill(buffer: scratch, range: 0..<Self.scratchRingBytes, value: 0)
                blit.fill(buffer: stateKV, range: 0..<stateBytes, value: 0)
                if freeTier1Bytes > 0 {
                    blit.fill(buffer: experts, range: freeTier1Start..<(freeTier1Start + freeTier1Bytes), value: 0)
                }
                // Touch 4-byte strides into `trunk` and `experts` via 16-byte self-copies into `scratch` to pre-fault read PTEs!
                let pageStride = 16 * 1_024 * 1_024
                var off = 0
                while off + 16 <= Self.trunkBytes {
                    blit.copy(from: trunk, sourceOffset: off, to: scratch, destinationOffset: 0, size: 16)
                    off += pageStride
                }
                off = 0
                while off + 16 <= expBytes {
                    blit.copy(from: experts, sourceOffset: off, to: scratch, destinationOffset: 0, size: 16)
                    off += pageStride
                }
                blit.fill(buffer: scratch, range: 0..<64, value: 0)
                blit.endEncoding()
            }
            warmCB.commit()
            warmCB.waitUntilCompleted()
        }

        self.isSealed = true
    }

    deinit {
        if let mapped = mtpExpertsMappedBase, mtpExpertsMappedBytes > 0 {
            _ = munmap(UnsafeMutableRawPointer(mutating: mapped), mtpExpertsMappedBytes)
        }
        if mtpExpertsMappedFD >= 0 {
            close(mtpExpertsMappedFD)
        }
        residencySet.endResidency()
        free(posixTier2Experts)
        free(posixTier2KV)
        free(posixTop16KEmbed)
    }

    /// Guardrail enforcing the V2 zero-allocation law after startup.
    public func allocateGPU(byteCount: Int) -> MTLBuffer {
        if isSealed {
            preconditionFailure("V2MemoryArena sealed: dynamic MTLBuffer allocation (\(byteCount) B) is forbidden")
        }
        guard let buf = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
            preconditionFailure("V2MemoryArena unsealed allocation failed (\(byteCount) B)")
        }
        return buf
    }

    /// Total wired `IOGPU` allocation size in MiB (`4,032.03125 MiB` baseline, `4,160.0625 MiB` shifted).
    public var wiredIOGPUMiB: Double {
        Double(profile.totalWiredBytes) / (1024.0 * 1024.0)
    }

    /// Fast local-RAM Top-16K Tekken token embedding dequantize (`0` ring ops, `< 3 us`).
    @inline(__always)
    public func dequantizeTop16KEmbedding(tokenID: Int, into dst: UnsafeMutablePointer<Float>) {
        precondition(tokenID >= 0 && tokenID < V2Constants.top16KEmbedRows)
        let rowPtr = posixTop16KEmbed
            .advanced(by: tokenID * V2Constants.q8EmbedRowBytes)
            .assumingMemoryBound(to: UInt8.self)
        Q8G32Codec.dequantizeContiguousRow(src: rowPtr, cols: V2Constants.hiddenSize, into: dst)
    }

    /// Returns pointer to Dynamic Tier-1 `HOBBIT-2D32` slot `0..<dynamicTier1HobbitSlots` inside `expertArenaBuffer`.
    @inline(__always)
    public func dynamicTier1SlotPointer(_ dynamicSlot: Int) -> UnsafeMutableRawPointer {
        precondition(dynamicSlot >= 0 && dynamicSlot < adaptiveTier1HobbitSlots)
        return expertArenaBuffer.contents()
            .advanced(by: Self.adaptiveTier1Offset + dynamicSlot * V2Constants.hobbitSliceBytes)
    }

    /// Returns byte offset inside `expertArenaBuffer` for Dynamic Tier-1 slot (`0..<611` across baseline/shifted profiles).
    @inline(__always)
    public static func dynamicTier1ArenaOffset(_ dynamicSlot: Int, maxSlots: Int = V2Constants.dynamicTier1HobbitSlots) -> Int {
        precondition(dynamicSlot >= 0 && dynamicSlot < maxSlots)
        return adaptiveTier1Offset + dynamicSlot * V2Constants.hobbitSliceBytes
    }

    /// Returns pointer to Tier-2 unwired POSIX `HOBBIT-2D32` slot `0..<tier2PosixExpertSlots`.
    @inline(__always)
    public func posixTier2ExpertSlotPointer(_ tier2Slot: Int) -> UnsafeMutableRawPointer {
        precondition(tier2Slot >= 0 && tier2Slot < profile.tier2PosixExpertSlots)
        return posixTier2Experts.advanced(by: tier2Slot * V2Constants.hobbitSliceBytes)
    }

    // MARK: - Mach Process Footprint & Host Swap Telemetry

    /// Compatibility wrapper for callers that do not need error propagation.
    /// Gate code should use `readFootprintAndSwapOrThrow()` so a Mach failure is never
    /// reported as a zero-footprint/zero-swap sample.
    public static func readFootprintAndSwap() -> (physFootprintMiB: Double, swapouts: UInt64, swapins: UInt64) {
        do {
            return try readFootprintAndSwapOrThrow()
        } catch {
            preconditionFailure("V2MemoryArena telemetry unavailable: \(error)")
        }
    }

    /// Reads process physical footprint and host swap counters without hiding Mach errors.
    /// `vm_statistics64` swap counters are host-wide; the soak gate therefore measures
    /// node-wide swap activity, not just the test process.
    public static func readFootprintAndSwapOrThrow() throws -> (physFootprintMiB: Double, swapouts: UInt64, swapins: UInt64) {
        var vmInfo = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else {
            throw ArenaError.telemetryFailed("task_info(TASK_VM_INFO) returned \(kr)")
        }

        var vmStats = vm_statistics64()
        var hostCount = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let hkr = withUnsafeMutablePointer(to: &vmStats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(hostCount)) { intPtr in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &hostCount)
            }
        }
        guard hkr == KERN_SUCCESS else {
            throw ArenaError.telemetryFailed("host_statistics64(HOST_VM_INFO64) returned \(hkr)")
        }
        return (
            Double(vmInfo.phys_footprint) / (1024.0 * 1024.0),
            UInt64(vmStats.swapouts),
            UInt64(vmStats.swapins)
        )
    }

    // MARK: - Internal Helpers

    private static func touchPages(_ base: UnsafeMutableRawPointer, byteCount: Int) {
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var offset = 0
        while offset < byteCount {
            ptr[offset] = 0
            offset += pageSize
        }
    }

    /// Lazily `mmap`s `mtp_experts_v2.bin` (`272 MiB`) read-only without wiring `IOGPU` pages,
    /// allowing Block-40 MTP to stage only the `<= 32` active routed experts into the tail of `expertArenaBuffer`.
    public func ensureMappedMTPExperts(nodeDirectory: URL) throws -> UnsafeRawPointer {
        if let mapped = mtpExpertsMappedBase {
            return mapped
        }
        let expected = V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitDSliceBytes
        let mtpURL = nodeDirectory.appendingPathComponent("mtp_experts_v2.bin")
        let fd = open(mtpURL.path, O_RDONLY)
        guard fd >= 0 else {
            throw ArenaError.artifactLoadFailed("cannot open \(mtpURL.path) errno=\(errno)")
        }
        var st = stat()
        guard fstat(fd, &st) == 0, Int(st.st_size) == expected else {
            close(fd)
            throw ArenaError.artifactLoadFailed("unexpected mtp_experts_v2.bin size \(st.st_size) (expected \(expected))")
        }
        let raw = mmap(nil, expected, PROT_READ, MAP_PRIVATE, fd, 0)
        guard let raw, raw != MAP_FAILED else {
            let err = errno
            close(fd)
            throw ArenaError.artifactLoadFailed("mmap mtp_experts_v2.bin failed errno=\(err)")
        }
        _ = posix_madvise(raw, expected, POSIX_MADV_WILLNEED)
        // Fault every 16 KiB page once during lazy first-use setup so per-hop active-expert staging
        // hits clean page-cache RAM (~60 us memcpy, 0 NVMe reads during decode, 0 IOGPU wired bytes!).
        var checksum: UInt8 = 0
        let bytes = raw.assumingMemoryBound(to: UInt8.self)
        var off = 0
        while off < expected {
            checksum &+= bytes[off]
            off += Self.pageSize
        }
        withExtendedLifetime(checksum) {}
        self.mtpExpertsMappedFD = fd
        self.mtpExpertsMappedBase = UnsafeRawPointer(raw)
        self.mtpExpertsMappedBytes = expected
        return UnsafeRawPointer(raw)
    }

    /// Reloads the 512 pinned MTP expert slices after borrowed Dynamic Tier-1
    /// slots overlapped the MTP region during K0 decode.
    public func reloadPinnedMTPExperts(nodeDirectory: URL) throws {
        let experts = expertArenaBuffer.contents()
        let offset = pinnedMTPHobbitBufferOffset
        let expected = V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitDSliceBytes
        guard offset + expected <= expertArenaBuffer.length else {
            throw ArenaError.artifactLoadFailed("MTP expert region out of expertArenaBuffer bounds")
        }
        let mtpURL = nodeDirectory.appendingPathComponent("mtp_experts_v2.bin")
        let got = try Self.readEntireFileFNOCACHE(
            url: mtpURL,
            into: experts.advanced(by: offset),
            maxCapacity: expected
        )
        guard got == expected else {
            throw ArenaError.artifactLoadFailed("unexpected mtp_experts_v2.bin size \(got) (expected \(expected))")
        }
        mtpExpertsLoaded = true
    }

    private static func writeArenaHeader(
        into base: UnsafeMutableRawPointer,
        dynamicSlots: Int = V2Constants.dynamicTier1HobbitSlots,
        mxfp4Slots: Int = V2Constants.pinnedMXFP4Slots,
        warmSlots: Int = V2Constants.pinnedWarmHobbitSlots
    ) {
        memset(base, 0, V2Constants.arenaHeaderBytes)
        let u32 = base.assumingMemoryBound(to: UInt32.self)
        u32[0] = 0x3256_5241 // "ARV2"
        u32[1] = 1
        u32[2] = UInt32(mxfp4Slots)
        u32[3] = UInt32(warmSlots)
        u32[4] = UInt32(dynamicSlots)
        u32[5] = UInt32(V2Constants.pinnedMTPHobbitSlots)
        let crc = Hobbit2D32Layout.crc32(base.assumingMemoryBound(to: UInt8.self), count: 24)
        u32[6] = crc
    }

    private static func readAndValidateManifest(_ nodeDir: URL) throws -> V2NodeManifest {
        let manifestURL = nodeDir.appendingPathComponent("manifest_v2.json")
        let manifest = try JSONDecoder().decode(
            V2NodeManifest.self,
            from: Data(contentsOf: manifestURL)
        )
        guard manifest.trunkRawBytes <= UInt64(Self.trunkBytes),
              manifest.trunkAlignedBytes <= UInt64(Self.trunkBytes) else {
            throw ArenaError.artifactLoadFailed("trunk manifest exceeds trunkBuffer capacity")
        }
        guard manifest.hotExpertSlots.count == V2Constants.pinnedHotTargetSlots else {
            throw ArenaError.artifactLoadFailed(
                "expected \(V2Constants.pinnedHotTargetSlots) pinned hot slots, got \(manifest.hotExpertSlots.count)"
            )
        }

        var keys: Set<Int> = []
        var offsets: Set<Int> = []
        var blockByOrdinal: [Int: Int] = [:]
        var intervals: [(start: Int, end: Int)] = []
        intervals.reserveCapacity(manifest.hotExpertSlots.count)
        for entry in manifest.hotExpertSlots {
            guard (0..<V2Constants.moeBlockCount).contains(entry.moeOrdinal),
                  Int(entry.expertID) < V2Constants.routedExpertsPerBlock,
                  entry.arenaOffset <= UInt64(Int.max) else {
                throw ArenaError.artifactLoadFailed("invalid pinned hot slot key or arena offset")
            }
            let arenaOffset = Int(entry.arenaOffset)
            if let priorBlock = blockByOrdinal[entry.moeOrdinal] {
                guard priorBlock == entry.blockIndex else {
                    throw ArenaError.artifactLoadFailed("inconsistent blockIndex for MoE ordinal \(entry.moeOrdinal)")
                }
            } else {
                blockByOrdinal[entry.moeOrdinal] = entry.blockIndex
            }
            let key = entry.moeOrdinal * V2Constants.routedExpertsPerBlock + Int(entry.expertID)
            guard keys.insert(key).inserted, offsets.insert(arenaOffset).inserted else {
                throw ArenaError.artifactLoadFailed("duplicate pinned hot key or arena offset")
            }
            let expectedBytes = entry.isMXFP4 ? V2Constants.mxfp4SliceBytes : V2Constants.hobbitDSliceBytes
            guard entry.byteCount == expectedBytes else {
                throw ArenaError.artifactLoadFailed("wrong byteCount for pinned hot slot \(key)")
            }
            let end = arenaOffset.addingReportingOverflow(entry.byteCount)
            guard !end.overflow else {
                throw ArenaError.artifactLoadFailed("pinned hot slot offset overflow")
            }
            if entry.isMXFP4 {
                guard arenaOffset >= Self.pinnedMXFP4Offset,
                      end.partialValue <= Self.pinnedWarmHobbitOffset else {
                    throw ArenaError.artifactLoadFailed("MXFP4 pinned slot outside its arena region")
                }
            } else {
                guard arenaOffset >= Self.pinnedWarmHobbitOffset,
                      end.partialValue <= Self.dynamicTier1Offset else {
                    throw ArenaError.artifactLoadFailed("HOBBIT pinned slot outside its arena region")
                }
            }
            intervals.append((arenaOffset, end.partialValue))
        }
        intervals.sort { $0.start < $1.start }
        for pair in zip(intervals, intervals.dropFirst()) where pair.0.end > pair.1.start {
            throw ArenaError.artifactLoadFailed("overlapping pinned hot arena ranges")
        }
        return manifest
    }

    /// Resolves the active variant artifact node directory (`TTDD_V3_VARIANT_ROOT` override or sibling
    /// `models/mistral5nano-v3g|v3e/<node>`); returns nil for locked Variant D (uses V2 node files).
    public static func variantArtifactNodeDirectory(nodeDir: URL) -> URL? {
        guard V3VariantRuntime.isVariant else { return nil }
        if let override = ProcessInfo.processInfo.environment["TTDD_V3_VARIANT_ROOT"], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
                .appendingPathComponent(nodeDir.lastPathComponent, isDirectory: true)
        }
        return nodeDir
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(V3VariantRuntime.artifactRootName, isDirectory: true)
            .appendingPathComponent(nodeDir.lastPathComponent, isDirectory: true)
    }

    public static func resolveVariantCodebookSource(nodeDir: URL) -> URL? {
        guard let dir = variantArtifactNodeDirectory(nodeDir: nodeDir) else { return nil }
        return dir.appendingPathComponent("codebooks4d_v3.bin")
    }

    public static func resolveAllHobbitExpertSource(nodeDir: URL) -> URL {
        if let env = ProcessInfo.processInfo.environment["TTDD_V3_EXPERTS_FILE"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        if V3ExactMXFP4Runtime.enabled {
            let source = nodeDir
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("mistral5nano-fast", isDirectory: true)
                .appendingPathComponent(nodeDir.lastPathComponent, isDirectory: true)
                .appendingPathComponent("experts.bin")
            return source
        }
        if let variantDir = variantArtifactNodeDirectory(nodeDir: nodeDir) {
            return variantDir.appendingPathComponent("experts_v3.bin")
        }
        let siblingModels = nodeDir
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("mistral5nano-v3", isDirectory: true)
            .appendingPathComponent(nodeDir.lastPathComponent, isDirectory: true)
        let candidate = siblingModels.appendingPathComponent("experts_v3.bin")
        if FileManager.default.fileExists(atPath: candidate.path) {
            return candidate
        }
        return nodeDir.appendingPathComponent("experts_tail_v2.bin")
    }

    private static func populateFromArtifacts(
        nodeDir: URL,
        manifest: V2NodeManifest,
        trunkPtr: UnsafeMutableRawPointer,
        expertsPtr: UnsafeMutableRawPointer,
        top16KPtr: UnsafeMutableRawPointer,
        mtpHobbitOffset: Int = V2MemoryArena.pinnedMTPHobbitOffset
    ) throws -> (trunkBytes: Int, codebooksOffset: Int) {
        // 1. Load `trunk_v2.bin` + `codebooks4d_v2.bin` into `trunkBuffer`
        let trunkURL = nodeDir.appendingPathComponent("trunk_v2.bin")
        let trunkBytesRead = try readEntireFileFNOCACHE(url: trunkURL, into: trunkPtr, maxCapacity: Self.trunkBytes)
        let cbOffset = V2Constants.alignUp(trunkBytesRead, to: Self.pageSize)
        let expectedCodebookBytes = 29 * V2Constants.codebook4DLayerBytes
        guard cbOffset <= Self.trunkBytes,
              Self.trunkBytes - cbOffset >= expectedCodebookBytes else {
            throw ArenaError.artifactLoadFailed("codebooks4d_v2.bin exceeds trunkBuffer capacity")
        }
        let cbURL = Self.resolveVariantCodebookSource(nodeDir: nodeDir)
            ?? nodeDir.appendingPathComponent("codebooks4d_v2.bin")
        let expectedActiveCodebookBytes = V3VariantRuntime.isVariant
            ? 28 * V2Constants.targetCodebookLayerBytes + V2Constants.codebook4DLayerBytes
            : expectedCodebookBytes
        let cbBytes = try readEntireFileFNOCACHE(
            url: cbURL,
            into: trunkPtr.advanced(by: cbOffset),
            maxCapacity: Self.trunkBytes - cbOffset
        )
        guard cbBytes == expectedActiveCodebookBytes else {
            throw ArenaError.artifactLoadFailed("unexpected \(cbURL.lastPathComponent) size \(cbBytes) (expected \(expectedActiveCodebookBytes))")
        }

        // 2. Expert hot/warm seeding.
        if V2MemoryArena.v3AllHobbit {
            // All-HOBBIT mode: seed every manifest hot expert (both former MXFP4
            // and warm HOBBIT keys) as canonical HOBBIT slices into sequential
            // adaptive Tier-1 slots from the deduplicated `experts_v3.bin`
            // (fallback: V2 all-HOBBIT tail; both use key * 557,056 layout).
            let sourceURL = Self.resolveAllHobbitExpertSource(nodeDir: nodeDir)
            let srcFD = open(sourceURL.path, O_RDONLY)
            guard srcFD >= 0 else {
                throw ArenaError.artifactLoadFailed("cannot open \(sourceURL.path)")
            }
            defer { close(srcFD) }
            guard fcntl(srcFD, F_NOCACHE, 1) != -1 else {
                throw ArenaError.artifactLoadFailed("fcntl(F_NOCACHE) failed for \(sourceURL.path) errno=\(errno)")
            }
            var seedSlot = 0
            for entry in Self.allHobbitSeedEntries(from: manifest.hotExpertSlots) {
                let key = entry.moeOrdinal * V2Constants.routedExpertsPerBlock + Int(entry.expertID)
                let dst = expertsPtr.advanced(by: Self.adaptiveTier1Offset + seedSlot * V2Constants.hobbitSliceBytes)
                try preadFull(
                    fd: srcFD,
                    into: dst,
                    byteCount: V2Constants.hobbitSliceBytes,
                    offset: UInt64(key) * UInt64(V2Constants.hobbitSliceBytes)
                )
                seedSlot += 1
            }
            guard seedSlot <= V2MemoryArena.v3AllHobbitAdaptiveTier1Slots else {
                throw ArenaError.artifactLoadFailed("all-HOBBIT warm seed exceeds adaptive Tier-1 slots")
            }
        } else {
            // V2 baseline: load `experts_hot_v2.bin` slices into their exact `arenaOffset` slots.
            let hotURL = nodeDir.appendingPathComponent("experts_hot_v2.bin")
            let hotFD = open(hotURL.path, O_RDONLY)
            guard hotFD >= 0 else {
                throw ArenaError.artifactLoadFailed("cannot open \(hotURL.path)")
            }
            defer { close(hotFD) }
            guard fcntl(hotFD, F_NOCACHE, 1) != -1 else {
                throw ArenaError.artifactLoadFailed("fcntl(F_NOCACHE) failed for \(hotURL.path) errno=\(errno)")
            }

            for entry in manifest.hotExpertSlots {
                guard Int(entry.arenaOffset) + entry.byteCount <= Self.dynamicTier1Offset else {
                    throw ArenaError.artifactLoadFailed("hot expert arenaOffset out of pinned bounds")
                }
                try preadFull(
                    fd: hotFD,
                    into: expertsPtr.advanced(by: Int(entry.arenaOffset)),
                    byteCount: entry.byteCount,
                    offset: entry.fileOffset
                )
            }
        }

        // 3. MTP experts (`mtp_experts_v2.bin`, 285 MiB) are loaded lazily on first
        // Tree-MTP/MTP use via `reloadPinnedMTPExperts(nodeDirectory:)`. In exact
        // all-MXFP4 borrow mode their arena region overlaps the 341 borrowed Dynamic
        // Tier-1 slots, so loading them here would both waste startup I/O and be
        // overwritten by the Tier-1 zero-fill below. File size/SHA validation still
        // runs in `V2ArtifactLoader.validateNodeArtifacts` (`verifyDigests`).

        // 4. Load `embed_top16k_q8.bin` into unwired `posixTop16KEmbed`
        let localTop16 = nodeDir.appendingPathComponent("embed_top16k_q8.bin")
        let parentTop16 = nodeDir.deletingLastPathComponent().appendingPathComponent("embed_top16k_q8.bin")
        let resolvedTop16 = FileManager.default.fileExists(atPath: localTop16.path) ? localTop16 : parentTop16
        let topBytes = try readEntireFileFNOCACHE(
            url: resolvedTop16,
            into: top16KPtr,
            maxCapacity: Self.posixTop16KEmbedBytes
        )
        guard topBytes == Self.posixTop16KEmbedBytes else {
            throw ArenaError.artifactLoadFailed("unexpected embed_top16k_q8.bin size \(topBytes)")
        }

        return (trunkBytesRead, cbOffset)
    }

    private static func readEntireFileFNOCACHE(
        url: URL,
        into dst: UnsafeMutableRawPointer,
        maxCapacity: Int
    ) throws -> Int {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw ArenaError.artifactLoadFailed("cannot open \(url.path)")
        }
        defer { close(fd) }
        guard fcntl(fd, F_NOCACHE, 1) != -1 else {
            throw ArenaError.artifactLoadFailed("fcntl(F_NOCACHE) failed for \(url.path) errno=\(errno)")
        }

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw ArenaError.artifactLoadFailed("fstat failed on \(url.path)")
        }
        guard st.st_size >= 0 else {
            throw ArenaError.artifactLoadFailed("negative file size for \(url.path)")
        }
        let size = Int(st.st_size)
        guard size <= maxCapacity else {
            throw ArenaError.artifactLoadFailed("\(url.lastPathComponent) (\(size) B) exceeds capacity (\(maxCapacity) B)")
        }
        try preadFull(fd: fd, into: dst, byteCount: size, offset: 0)
        return size
    }

    private static func preadFull(
        fd: Int32,
        into dst: UnsafeMutableRawPointer,
        byteCount: Int,
        offset: UInt64
    ) throws {
        guard byteCount >= 0, offset <= UInt64(Int64.max) else {
            throw ArenaError.artifactLoadFailed("invalid pread range (offset=\(offset), byteCount=\(byteCount))")
        }
        var done = 0
        while done < byteCount {
            let chunk = min(4 * 1024 * 1024, byteCount - done)
            let r = pread(fd, dst.advanced(by: done), chunk, off_t(offset) + off_t(done))
            guard r > 0 else {
                throw ArenaError.artifactLoadFailed("short pread at \(offset + UInt64(done)) errno=\(errno)")
            }
            done += r
        }
    }
}
