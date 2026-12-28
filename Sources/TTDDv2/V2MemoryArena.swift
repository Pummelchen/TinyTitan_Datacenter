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

    // Exact 4 IOGPU MTLBuffers (sum = 4,227,891,200 B = 4,032.03125 MiB)
    public static let trunkBytes: Int       = 1_335_885_824 // 1,274.000 MiB (.storageModeShared)
    public static let expertArenaBytes: Int = 2_398_748_672 // 2,287.625 MiB (64KiB hdr + 1,472*816KiB + 2,098*544KiB)
    public static let stateAndKVBytes: Int  =   385_875_968 //   368.000 MiB (216 GDP + 82 T1 KV + 66 FP8 Indexer + 2.8 MTP KV + 1.2 meta)
    public static let scratchRingBytes: Int =   107_380_736 //   102.406 MiB (6,554 * 16,384 B; holds activations + V2ExpertSlotDescriptor tables)

    // Exact 3 Unwired Symmetric POSIX Buffers (sum = 822,083,584 B = 784.000 MiB)
    public static let posixTier2ExpertBytes: Int = 668_467_200 // 637.500 MiB (1,200 * 557,056 B)
    public static let posixTier2KVBytes: Int     = 100_139_008 //  95.500 MiB (23,040 q8 or 45,056 q4 8-layer KV rows)
    public static let posixTop16KEmbedBytes: Int =  53_477_376 //  51.000 MiB (embed_top16k_q8.bin on ALL 4 ranks)

    // `expertArenaBuffer` region offsets
    public static let arenaHeaderOffset: Int      = 0
    public static let pinnedMXFP4Offset: Int      = V2Constants.arenaHeaderBytes // 65,536
    public static let pinnedWarmHobbitOffset: Int = pinnedMXFP4Offset + V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes // 1,230,045,184
    public static let dynamicTier1Offset: Int     = pinnedWarmHobbitOffset + V2Constants.pinnedWarmHobbitSlots * V2Constants.hobbitSliceBytes // 1,907,425,280
    public static let pinnedMTPHobbitOffset: Int  = dynamicTier1Offset + V2Constants.dynamicTier1HobbitSlots * V2Constants.hobbitSliceBytes // 2,113,536,000

    public enum ArenaError: Error, CustomStringConvertible, Sendable {
        case allocationFailed(String)
        case residencySetFailed(String)
        case artifactLoadFailed(String)

        public var description: String {
            switch self {
            case .allocationFailed(let s): return "V2MemoryArena allocation failed: \(s)"
            case .residencySetFailed(let s): return "V2MemoryArena residencySet failed: \(s)"
            case .artifactLoadFailed(let s): return "V2MemoryArena artifact load failed: \(s)"
            }
        }
    }

    public let device: MTLDevice
    public let trunkBuffer: MTLBuffer
    public let expertArenaBuffer: MTLBuffer
    public let stateAndKVBuffer: MTLBuffer
    public let scratchRingBuffer: MTLBuffer
    public let residencySet: MTLResidencySet

    public let posixTier2Experts: UnsafeMutableRawPointer
    public let posixTier2KV: UnsafeMutableRawPointer
    public let posixTop16KEmbed: UnsafeMutableRawPointer

    public private(set) var isSealed: Bool = false
    public private(set) var trunkLoadedBytes: Int = 0
    public private(set) var codebooksOffsetInTrunk: Int = 0

    /// Allocates, populates (when `v2NodeDirectory` is supplied), wires the 4 `MTLBuffer`s via `MTLResidencySet`,
    /// touches all POSIX pages, and permanently seals the arena.
    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue? = nil,
        v2NodeDirectory: URL? = nil
    ) throws {
        self.device = device

        guard let trunk = device.makeBuffer(length: Self.trunkBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("trunkBuffer (\(Self.trunkBytes) B)")
        }
        guard let experts = device.makeBuffer(length: Self.expertArenaBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("expertArenaBuffer (\(Self.expertArenaBytes) B)")
        }
        guard let stateKV = device.makeBuffer(length: Self.stateAndKVBytes, options: .storageModeShared) else {
            throw ArenaError.allocationFailed("stateAndKVBuffer (\(Self.stateAndKVBytes) B)")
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
        guard posix_memalign(&pT2E, Self.pageSize, Self.posixTier2ExpertBytes) == 0, let pT2E else {
            throw ArenaError.allocationFailed("posixTier2Experts (\(Self.posixTier2ExpertBytes) B)")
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
        Self.touchPages(experts.contents(), byteCount: Self.expertArenaBytes)
        Self.touchPages(stateKV.contents(), byteCount: Self.stateAndKVBytes)
        Self.touchPages(scratch.contents(), byteCount: Self.scratchRingBytes)
        Self.touchPages(pT2E, byteCount: Self.posixTier2ExpertBytes)
        Self.touchPages(pT2K, byteCount: Self.posixTier2KVBytes)
        Self.touchPages(pTop16, byteCount: Self.posixTop16KEmbedBytes)

        // Populate V2ArenaHeader (64 KiB)
        Self.writeArenaHeader(into: experts.contents())

        // Load packed V2 artifacts if a node directory was provided
        if let dir = v2NodeDirectory {
            do {
                let loaded = try Self.populateFromArtifacts(
                    nodeDir: dir,
                    trunkPtr: trunk.contents(),
                    expertsPtr: experts.contents(),
                    top16KPtr: pTop16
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
        desc.label = "ttdd.v2.iogpu4032"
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

        self.isSealed = true
    }

    deinit {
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

    /// Total wired `IOGPU` allocation size in MiB (`4,032.03125 MiB`).
    public var wiredIOGPUMiB: Double {
        Double(Self.trunkBytes + Self.expertArenaBytes + Self.stateAndKVBytes + Self.scratchRingBytes)
            / (1024.0 * 1024.0)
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

    /// Returns pointer to Dynamic Tier-1 `HOBBIT-2D32` slot `0..<370` inside `expertArenaBuffer`.
    @inline(__always)
    public func dynamicTier1SlotPointer(_ dynamicSlot: Int) -> UnsafeMutableRawPointer {
        precondition(dynamicSlot >= 0 && dynamicSlot < V2Constants.dynamicTier1HobbitSlots)
        return expertArenaBuffer.contents()
            .advanced(by: Self.dynamicTier1Offset + dynamicSlot * V2Constants.hobbitSliceBytes)
    }

    /// Returns byte offset inside `expertArenaBuffer` for Dynamic Tier-1 slot `0..<370`.
    @inline(__always)
    public static func dynamicTier1ArenaOffset(_ dynamicSlot: Int) -> Int {
        precondition(dynamicSlot >= 0 && dynamicSlot < V2Constants.dynamicTier1HobbitSlots)
        return dynamicTier1Offset + dynamicSlot * V2Constants.hobbitSliceBytes
    }

    /// Returns pointer to Tier-2 unwired POSIX `HOBBIT-2D32` slot `0..<1200`.
    @inline(__always)
    public func posixTier2ExpertSlotPointer(_ tier2Slot: Int) -> UnsafeMutableRawPointer {
        precondition(tier2Slot >= 0 && tier2Slot < V2Constants.tier2PosixExpertSlots)
        return posixTier2Experts.advanced(by: tier2Slot * V2Constants.hobbitSliceBytes)
    }

    // MARK: - Mach Process Footprint & Host Swap Telemetry

    public static func readFootprintAndSwap() -> (physFootprintMiB: Double, swapouts: UInt64, swapins: UInt64) {
        var vmInfo = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        let footprintMiB = (kr == KERN_SUCCESS)
            ? Double(vmInfo.phys_footprint) / (1024.0 * 1024.0)
            : 0.0

        var vmStats = vm_statistics64()
        var hostCount = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let hkr = withUnsafeMutablePointer(to: &vmStats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(hostCount)) { intPtr in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &hostCount)
            }
        }
        let swapouts = (hkr == KERN_SUCCESS) ? UInt64(vmStats.swapouts) : 0
        let swapins = (hkr == KERN_SUCCESS) ? UInt64(vmStats.swapins) : 0
        return (footprintMiB, swapouts, swapins)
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

    private static func writeArenaHeader(into base: UnsafeMutableRawPointer) {
        memset(base, 0, V2Constants.arenaHeaderBytes)
        let u32 = base.assumingMemoryBound(to: UInt32.self)
        u32[0] = 0x3256_5241 // "ARV2"
        u32[1] = 1
        u32[2] = UInt32(V2Constants.pinnedMXFP4Slots)
        u32[3] = UInt32(V2Constants.pinnedWarmHobbitSlots)
        u32[4] = UInt32(V2Constants.dynamicTier1HobbitSlots)
        u32[5] = UInt32(V2Constants.pinnedMTPHobbitSlots)
        let crc = Hobbit2D32Layout.crc32(base.assumingMemoryBound(to: UInt8.self), count: 24)
        u32[6] = crc
    }

    private static func populateFromArtifacts(
        nodeDir: URL,
        trunkPtr: UnsafeMutableRawPointer,
        expertsPtr: UnsafeMutableRawPointer,
        top16KPtr: UnsafeMutableRawPointer
    ) throws -> (trunkBytes: Int, codebooksOffset: Int) {
        let manifestURL = nodeDir.appendingPathComponent("manifest_v2.json")
        let manifest = try JSONDecoder().decode(
            V2NodeManifest.self,
            from: Data(contentsOf: manifestURL)
        )

        // 1. Load `trunk_v2.bin` + `codebooks4d_v2.bin` into `trunkBuffer`
        let trunkURL = nodeDir.appendingPathComponent("trunk_v2.bin")
        let trunkBytesRead = try readEntireFileFNOCACHE(url: trunkURL, into: trunkPtr, maxCapacity: Self.trunkBytes)
        let cbOffset = V2Constants.alignUp(trunkBytesRead, to: Self.pageSize)
        let cbURL = nodeDir.appendingPathComponent("codebooks4d_v2.bin")
        let cbBytes = try readEntireFileFNOCACHE(
            url: cbURL,
            into: trunkPtr.advanced(by: cbOffset),
            maxCapacity: Self.trunkBytes - cbOffset
        )
        guard cbBytes == 29 * V2Constants.codebook4DLayerBytes else {
            throw ArenaError.artifactLoadFailed("unexpected codebooks4d_v2.bin size \(cbBytes)")
        }

        // 2. Load `experts_hot_v2.bin` slices into their exact `arenaOffset` slots (`MXFP4` region + warm `HOBBIT` region)
        let hotURL = nodeDir.appendingPathComponent("experts_hot_v2.bin")
        let hotFD = open(hotURL.path, O_RDONLY)
        guard hotFD >= 0 else {
            throw ArenaError.artifactLoadFailed("cannot open \(hotURL.path)")
        }
        defer { close(hotFD) }
        _ = fcntl(hotFD, F_NOCACHE, 1)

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

        // 3. Load all `512` `mtp_experts_v2.bin` into `pinnedMTPHobbitOffset`
        let mtpURL = nodeDir.appendingPathComponent("mtp_experts_v2.bin")
        let mtpBytes = try readEntireFileFNOCACHE(
            url: mtpURL,
            into: expertsPtr.advanced(by: Self.pinnedMTPHobbitOffset),
            maxCapacity: V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitSliceBytes
        )
        guard mtpBytes == V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitSliceBytes else {
            throw ArenaError.artifactLoadFailed("unexpected mtp_experts_v2.bin size \(mtpBytes)")
        }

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
        _ = fcntl(fd, F_NOCACHE, 1)

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw ArenaError.artifactLoadFailed("fstat failed on \(url.path)")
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
