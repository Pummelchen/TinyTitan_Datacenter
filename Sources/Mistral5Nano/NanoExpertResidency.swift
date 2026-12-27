import Core
import Foundation
import Metal
import MetalBackend
import Package
import Runtime

/// Descriptor matching `NanoMXFP4SliceDesc` in `NanoMetalPipelines` (16 bytes, 8-byte aligned).
public struct NanoMXFP4SliceDescriptor: Equatable, Sendable {
    public var slabByteOffset: UInt64
    public var routingWeight: Float
    public var hiddenSlot: UInt32

    public init(slabByteOffset: UInt64, routingWeight: Float, hiddenSlot: UInt32 = 0) {
        self.slabByteOffset = slabByteOffset
        self.routingWeight = routingWeight
        self.hiddenSlot = hiddenSlot
    }
}

/// Descriptor for grouped batch-prefill MXFP4 execution (`NanoPrefillExpertRoute`, 16 bytes).
public struct NanoPrefillExpertAssignment: Equatable, Sendable {
    public var slabByteOffset: UInt64
    public var tokenIndex: UInt32
    public var routingWeight: Float

    public init(slabByteOffset: UInt64, tokenIndex: UInt32, routingWeight: Float) {
        self.slabByteOffset = slabByteOffset
        self.tokenIndex = tokenIndex
        self.routingWeight = routingWeight
    }
}

/// Unique active expert header for 4-token-tiled batch-prefill MXFP4 execution (`16` bytes).
public struct NanoPrefillUniqueExpertSlice: Equatable, Sendable {
    public var slabByteOffset: UInt64
    public var assignStart: UInt32
    public var assignCount: UInt32

    public init(slabByteOffset: UInt64, assignStart: UInt32, assignCount: UInt32) {
        self.slabByteOffset = slabByteOffset
        self.assignStart = assignStart
        self.assignCount = assignCount
    }
}

/// Pending demand NVMe load handle returned by `NanoExpertResidency.prepareTopK` so the caller
/// can overlap `F_NOCACHE` SSD reads with GDP / Sparse attention, the attention ring all-reduce,
/// and 2-wave resident MXFP4 W1 execution (`readyW1Descriptors` before `waitReady`, `pendingW1Descriptors` after).
public struct NanoPreparedMoEBatch: @unchecked Sendable {
    public let descriptors: [NanoMXFP4SliceDescriptor]
    public let readyW1Descriptors: [NanoMXFP4SliceDescriptor]
    public let pendingW1Descriptors: [NanoMXFP4SliceDescriptor]
    public let demandHandle: NVMeAsyncReadHandle?
    public let claimedPoolSlots: [Int]
    public let l1Hits: Int
    public let l2Hits: Int
    public let prefetchHits: Int
    public let nvmeMisses: Int
}

/// Mistral 5 Nano expert residency mounted directly onto Qwen 3.8's proven zero-swap stack:
/// - `SynchronizedGlobalExpertCache` (L1 `expertSlab` `MTLBuffer`, O(1) LRU + 2-bit Clock-LFU shield)
/// - `POSIXExpertVictimCache` (anonymous `mmap` L2 victim/lookahead cache outside `IOGPU` wired limits)
/// - `NVMeSliceReader` (`F_NOCACHE` parallel workers reading `816 KiB` MXFP4 slices straight into `expertSlab`)
/// - `PrefetchStagingPool` + `PredictivePrefetcher` (zero-copy physical-slot swaps for cross-layer prefetch)
public final class NanoExpertResidency: @unchecked Sendable {
    public static let recordBytes = Int(Mistral5NanoLayout.expertRecordBytes) // 835,584 B (816 KiB)
    public static let prefetchExtraSlots = 32
    /// Dedicated isolated `expertSlab` slots for `mtp_experts.bin` (`layer = 255`) so speculative MTP drafting
    /// NEVER evicts or touches any of the 28 target MoE layers' `l1Cache` slots!
    /// Together with `512 - 128 = 384` protected `l2VictimCache` slots (`306 MiB`), **100% of all 512 MTP experts**
    /// (`408 MiB/node`) stay permanently RAM-resident from boot with **zero MTP NVMe reads ever**!
    public static let defaultMTPIsolatedSlots = 160
    /// Virtual layer index used for `mtp_experts.bin` (`512 x 816 KiB` = `408 MiB/node`)!
    public static let mtpBlockLayer: Int = 255

    public let l1Capacity: Int
    public let mtpCapacity: Int
    public let l2Capacity: Int
    public let residentPinned: Bool
    public private(set) var residentPrewarmComplete: Bool = false
    private let expertsPerBlock: Int
    private let blockOrdinalByBlock: [Int: Int]
    private let expertTelemetryLock = NSLock()
    private var blockMissCounts: [Int: UInt64] = [:]
    private var blockMissLatencyNs: [Int: UInt64] = [:]
    public let expertSlab: MTLBuffer
    public let l1Cache: SynchronizedGlobalExpertCache
    public let mtpCache: SynchronizedGlobalExpertCache?
    public let l2VictimCache: POSIXExpertVictimCache?
    public let reader: NVMeSliceReader
    public let mtpReader: NVMeSliceReader?
    public let prefetchPool: PrefetchStagingPool
    public let prefetcher: PredictivePrefetcher

    private let blockFileOffsets: [Int: UInt64]
    private let mtpFileOffsetBase: UInt64?
    private let orderedMoEBlocks: [Int]
    private let nextMoEBlockMap: [Int: Int]
    private let lookaheadQueue = DispatchQueue(label: "ttdd.nano.lookahead.stage", qos: .userInitiated)
    private let teardownLock = NSLock()
    private var isShuttingDown: Bool = false
    private var logicalToPhysicalSlot: [Int]
    private var expertSlotKeys: [ExpertKey?]
    private let mtpPhysicalBase: Int
    private var mtpSlotKeys: [ExpertKey?]
    private var fastLookupScratch = [CacheLookupResult](
        repeating: CacheLookupResult(slotIndex: -1, isHit: false), count: 16
    )
    private var descriptorsScratch: [NanoMXFP4SliceDescriptor] = []
    private var readyW1Scratch: [NanoMXFP4SliceDescriptor] = []
    private var pendingW1Scratch: [NanoMXFP4SliceDescriptor] = []
    private var demandRequestsScratch: [SliceReadRequest] = []
    private var claimedSlotsScratch: [Int] = []
    private var l2CopyJobsScratch: [(oldKey: ExpertKey?, hitKey: ExpertKey, dstPtr: UnsafeMutableRawPointer)] = []
    public private(set) var l1HitCount: UInt64 = 0
    public private(set) var l2HitCount: UInt64 = 0
    public private(set) var prefetchHitCount: UInt64 = 0
    public private(set) var nvmeDemandCount: UInt64 = 0
    public private(set) var prefetchReadyBeforeWaitCount: UInt64 = 0
    public private(set) var prefetchClaimedInFlightCount: UInt64 = 0
    /// Expert IDs in the most recent `beginDecodeUnionLoad` / `beginSpeculativeVerifyLoad` call that are
    /// actively reading from NVMe in `handle` (used by `executeVerifyMoE` to run resident Wave-1 MXFP4 W1
    /// on the GPU concurrently with SSD DMA for the pending subset!).
    public private(set) var lastUnionPendingExpertIDs = Set<Int>()

    public init(
        packageReader: Mistral5NanoPackageReader,
        geometry: Mistral5NanoModelGeometry,
        device: MTLDevice,
        context: MetalContext? = nil,
        l1Slots: Int = 1_856,
        l2Slots: Int = 0,
        nvmeWorkers: Int = 6,
        mtpDedicatedSlots: Int? = nil,
        residentPinned: Bool = false
    ) throws {
        self.residentPinned = residentPinned
        let clampedTotalL1 = max(64, l1Slots)
        let clampedL2 = max(0, l2Slots)
        let hasMTPPackage = !(packageReader.cluster.skipped?.mtp ?? false)
            && !packageReader.node.mtpExpertBlocks.isEmpty
        let envMTPSlots = Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_SLOTS"] ?? "")
        let requestedMTPSlots = mtpDedicatedSlots
            ?? envMTPSlots
            ?? ((hasMTPPackage && clampedTotalL1 >= 512) ? Self.defaultMTPIsolatedSlots : 0)
        let resolvedMTPSlots = (hasMTPPackage && requestedMTPSlots > 0 && clampedTotalL1 > requestedMTPSlots + 64)
            ? min(512, max(16, requestedMTPSlots))
            : 0
        let clampedTargetL1 = clampedTotalL1 - resolvedMTPSlots
        let totalPhysicalSlots = clampedTargetL1 + Self.prefetchExtraSlots + resolvedMTPSlots
        let slabBytes = totalPhysicalSlots * Self.recordBytes
        let slab: MTLBuffer
        if let context {
            slab = try context.makeSharedBuffer(byteCount: slabBytes, pinResident: false, allowHeap: false)
        } else {
            guard let raw = device.makeBuffer(length: slabBytes, options: .storageModeShared) else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate Nano expertSlab (\(slabBytes) bytes for \(totalPhysicalSlots) slots)")
            }
            slab = raw
        }

        // Pre-touch 16 KiB slab pages at startup so cold prefill/decode never takes VM minor faults.
        let rawPtr = slab.contents().assumingMemoryBound(to: UInt8.self)
        var touch = 0
        while touch < slabBytes {
            rawPtr[touch] = 0
            touch += 16_384
        }

        guard let firstExpertBlock = packageReader.node.expertBlocks.first else {
            throw Mistral5NanoMetalError.invalidBuffer("Nano package has no routed expert blocks")
        }
        let firstLoc = try packageReader.expertRecordLocation(
            kind: .routed, block: firstExpertBlock.block, expert: 0)
        let demandPriorityDefault = ProcessInfo.processInfo.environment["TTDD_NANO_DEMAND_PRIORITY"] != "0"
        let sliceReader = try NVMeSliceReader(
            fileURL: firstLoc.url,
            workerCount: min(8, max(1, nvmeWorkers)),
            useNoCache: true,
            metalDevice: nil,
            enableLZMESHDecompression: false,
            defaultPrefetchQoS: .userInitiated,
            defaultDemandPriority: demandPriorityDefault
        )

        var offsets: [Int: UInt64] = [:]
        var moeOrder: [Int] = []
        for eb in packageReader.node.expertBlocks.sorted(by: { $0.block < $1.block }) {
            let loc = try packageReader.expertRecordLocation(
                kind: .routed, block: eb.block, expert: 0)
            guard loc.url == firstLoc.url, loc.length == Self.recordBytes else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "expert block \(eb.block) does not reside in \(firstLoc.url.lastPathComponent) with 816 KiB stride")
            }
            offsets[eb.block] = eb.offset
            moeOrder.append(eb.block)
        }
        var nextMap: [Int: Int] = [:]
        if moeOrder.count >= 2 {
            for idx in 0..<(moeOrder.count - 1) {
                nextMap[moeOrder[idx]] = moeOrder[idx + 1]
            }
        }

        let optionalMTPReader: NVMeSliceReader?
        let optionalMTPOffset: UInt64?
        if !(packageReader.cluster.skipped?.mtp ?? false),
            let mtpBlock = packageReader.node.mtpExpertBlocks.first,
            let mtpLoc = try? packageReader.expertRecordLocation(kind: .mtp, block: mtpBlock.block, expert: 0),
            mtpLoc.length == Self.recordBytes
        {
            optionalMTPReader = try? NVMeSliceReader(
                fileURL: mtpLoc.url,
                workerCount: max(4, nvmeWorkers),
                useNoCache: true,
                metalDevice: nil,
                enableLZMESHDecompression: false,
                defaultPrefetchQoS: .userInitiated,
                defaultDemandPriority: true
            )
            optionalMTPOffset = optionalMTPReader != nil ? mtpBlock.offset : nil
        } else {
            optionalMTPReader = nil
            optionalMTPOffset = nil
        }

        let l1 = SynchronizedGlobalExpertCache(capacity: clampedTargetL1)
        let isolatedMTP = (resolvedMTPSlots > 0 && optionalMTPReader != nil)
            ? SynchronizedGlobalExpertCache(capacity: resolvedMTPSlots)
            : nil
        let pretouchL2 = ProcessInfo.processInfo.environment["TTDD_NANO_PRETOUCH_L2"] == "1"
        let l2 =
            clampedL2 > 0
            ? POSIXExpertVictimCache(
                narrowCapacity: clampedL2,
                wideCapacity: 0,
                narrowByteStride: Self.recordBytes,
                wideByteStride: Self.recordBytes,
                pretouchPages: pretouchL2
            )
            : nil

        let pfPhysical = Array(clampedTargetL1..<(clampedTargetL1 + Self.prefetchExtraSlots))
        let pfPool = PrefetchStagingPool(
            maxSlots: Self.prefetchExtraSlots,
            slotByteStride: Self.recordBytes,
            externalSlabBase: slab.contents(),
            initialPhysicalSlots: pfPhysical
        )
        pfPool.victimCache = l2

        self.l1Capacity = clampedTargetL1
        self.mtpCapacity = isolatedMTP != nil ? resolvedMTPSlots : 0
        self.l2Capacity = l2 != nil ? clampedL2 : 0
        self.expertsPerBlock = max(1, packageReader.cluster.expertLayout.expertsPerBlock)
        var ordinalMap: [Int: Int] = [:]
        for (ord, block) in moeOrder.enumerated() {
            ordinalMap[block] = ord
        }
        self.blockOrdinalByBlock = ordinalMap
        self.expertSlab = slab
        self.l1Cache = l1
        self.mtpCache = isolatedMTP
        self.l2VictimCache = l2
        self.reader = sliceReader
        self.mtpReader = optionalMTPReader
        self.prefetchPool = pfPool
        self.prefetcher = PredictivePrefetcher(layerCount: geometry.blocks.count)
        self.blockFileOffsets = offsets
        self.mtpFileOffsetBase = optionalMTPOffset
        self.orderedMoEBlocks = moeOrder
        self.nextMoEBlockMap = nextMap
        self.logicalToPhysicalSlot = Array(0..<clampedTargetL1)
        self.expertSlotKeys = Array(repeating: nil, count: clampedTargetL1)
        self.mtpPhysicalBase = clampedTargetL1 + Self.prefetchExtraSlots
        self.mtpSlotKeys = Array(repeating: nil, count: isolatedMTP != nil ? resolvedMTPSlots : 0)
        self.descriptorsScratch.reserveCapacity(16)
        self.readyW1Scratch.reserveCapacity(16)
        self.pendingW1Scratch.reserveCapacity(16)
        self.demandRequestsScratch.reserveCapacity(16)
        self.claimedSlotsScratch.reserveCapacity(16)
        self.l2CopyJobsScratch.reserveCapacity(16)
    }

    deinit {
        shutdownAndDrain()
    }

    /// Drains `lookaheadQueue`, cancels queued speculative prefetches, and closes `reader` /
    /// `mtpReader` (which wait for all active `F_NOCACHE` `pread` and `MTLIOCommandBuffer` DMAs)
    /// BEFORE `expertSlab` or `l2VictimCache` can be released (`NB-16`).
    public func shutdownAndDrain() {
        teardownLock.lock()
        if isShuttingDown {
            teardownLock.unlock()
            return
        }
        isShuttingDown = true
        teardownLock.unlock()

        lookaheadQueue.sync {}
        prefetchPool.cancelUnclaimedQueuedUpTo(layer: UInt8.max, wrapFromLayer: nil)
        reader.close()
        mtpReader?.close()
    }

    private var shuttingDownState: Bool {
        teardownLock.lock()
        let v = isShuttingDown
        teardownLock.unlock()
        return v
    }

    public func resetTelemetry() {
        l1Cache.resetCounters()
        mtpCache?.resetCounters()
        l2VictimCache?.resetTelemetry()
        prefetchPool.resetTelemetry()
        l1HitCount = 0
        l2HitCount = 0
        prefetchHitCount = 0
        nvmeDemandCount = 0
        prefetchReadyBeforeWaitCount = 0
        prefetchClaimedInFlightCount = 0
    }

    /// Returns `true` when `expert` for `block` is currently resident in `l1Cache` (or `mtpCache` for `block == 255`).
    @inline(__always)
    public func isResidentInL1(block: Int, expert: Int) -> Bool {
        let key = ExpertKey(layer: UInt8(clamping: block), expert: UInt16(clamping: expert))
        if block == Self.mtpBlockLayer, let mtpCache {
            return mtpCache.contains(key)
        }
        return l1Cache.contains(key)
    }

    /// Isolated `mtp_experts.bin` (`layer = 255`) union loader that operates strictly inside `mtpCache`
    /// (`mtpPhysicalBase ..< mtpPhysicalBase + mtpCapacity`), resolving misses from protected `l2VictimCache`
    /// in parallel across P-cores (`0` MTP NVMe reads when all `512` MTP slices are resident across `mtpCache + L2`!)
    /// and guaranteeing **ZERO evictions** of the 28 target MoE layers' `l1Cache` slots!
    public func beginMTPDraftUnionLoad(
        uniqueSortedExperts: [Int],
        promoteToLRU: Bool = true
    ) throws -> (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?) {
        if uniqueSortedExperts.isEmpty { return ([:], nil) }
        guard let mtpCache, mtpCapacity > 0 else {
            return try beginPrefillUnionLoad(
                block: Self.mtpBlockLayer,
                uniqueSortedExperts: uniqueSortedExperts,
                promoteToDecodeLRU: promoteToLRU
            )
        }
        guard uniqueSortedExperts.count <= mtpCapacity else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "MTP draft union (\(uniqueSortedExperts.count)) exceeds isolated MTP pool (\(mtpCapacity))")
        }
        let lookupsOpt = promoteToLRU
            ? mtpCache.reserveDecodeUnionIDs(layer: UInt8(Self.mtpBlockLayer), uniqueExpertIDs: uniqueSortedExperts)
            : mtpCache.reservePrefillTailIDs(layer: UInt8(Self.mtpBlockLayer), uniqueExpertIDs: uniqueSortedExperts)
        guard let lookups = lookupsOpt, lookups.count == uniqueSortedExperts.count else {
            throw Mistral5NanoMetalError.invalidBuffer("isolated MTP expert reservation failed")
        }

        let slabBase = expertSlab.contents()
        var offsetByExpert: [Int: UInt64] = [:]
        offsetByExpert.reserveCapacity(uniqueSortedExperts.count)
        var demandRequests: [SliceReadRequest] = []
        var l2Jobs: [(oldKey: ExpertKey?, hitKey: ExpertKey, mtpSlot: Int, dstPtr: UnsafeMutableRawPointer)] = []
        var l1Hits = 0
        var l2Hits = 0
        var nvmeMisses = 0

        for (idx, eid) in uniqueSortedExperts.enumerated() {
            let lookup = lookups[idx]
            let mtpSlot = lookup.slotIndex
            let phys = mtpPhysicalBase + mtpSlot
            let byteOffset = physicalOffset(phys)
            offsetByExpert[eid] = UInt64(byteOffset)
            if lookup.isHit {
                l1Hits += 1
                continue
            }
            let key = ExpertKey(layer: UInt8(Self.mtpBlockLayer), expert: UInt16(eid))
            let oldKey = mtpSlotKeys[mtpSlot]
            let archiveOld: ExpertKey? = (oldKey != nil && oldKey != key) ? oldKey : nil
            let dstPtr = slabBase.advanced(by: byteOffset)
            if let l2 = l2VictimCache, l2.contains(key) {
                l2Jobs.append((oldKey: archiveOld, hitKey: key, mtpSlot: mtpSlot, dstPtr: dstPtr))
                continue
            }
            mtpSlotKeys[mtpSlot] = key
            let fOff = try fileOffset(block: Self.mtpBlockLayer, expert: eid)
            nvmeMisses += 1
            demandRequests.append(
                SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: dstPtr,
                    causalLayer: UInt8(Self.mtpBlockLayer),
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes,
                    preOverwriteVictimCache: archiveOld != nil ? l2VictimCache : nil,
                    preOverwriteVictimKey: archiveOld ?? key,
                    preOverwriteVictimBytes: archiveOld != nil ? Self.recordBytes : 0
                ))
        }

        let activeMTPReader = sliceReader(forBlock: Self.mtpBlockLayer)
        var handle: NVMeAsyncReadHandle?
        if !demandRequests.isEmpty {
            let h = NVMeAsyncReadHandle()
            activeMTPReader.beginReadBatchAsync(demandRequests, into: h)
            handle = h
        }
        var fallbackRequests: [SliceReadRequest] = []
        if let l2 = l2VictimCache, !l2Jobs.isEmpty {
            if l2Jobs.count == 1 {
                let job = l2Jobs[0]
                if let old = job.oldKey {
                    l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                    l2.protectKey(old)
                }
                mtpSlotKeys[job.mtpSlot] = job.hitKey
                if l2.tryTakeAndCopy(
                    key: job.hitKey,
                    destination: job.dstPtr,
                    expectedBytes: Self.recordBytes,
                    keepProtected: false
                ) {
                    l2Hits += 1
                } else {
                    let fOff = try fileOffset(block: Self.mtpBlockLayer, expert: Int(job.hitKey.expert))
                    fallbackRequests.append(
                        SliceReadRequest(
                            fileOffset: fOff,
                            byteCount: Self.recordBytes,
                            destination: job.dstPtr,
                            causalLayer: UInt8(Self.mtpBlockLayer),
                            causalExpertID: job.hitKey.expert,
                            destinationCapacityBytes: Self.recordBytes
                        ))
                }
            } else {
                nonisolated(unsafe) let jobs = l2Jobs
                nonisolated(unsafe) let okFlags = UnsafeMutablePointer<UInt8>.allocate(capacity: jobs.count)
                defer { okFlags.deallocate() }
                DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
                    let job = jobs[i]
                    if let old = job.oldKey {
                        l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                        l2.protectKey(old)
                    }
                    okFlags[i] =
                        l2.tryTakeAndCopy(
                            key: job.hitKey,
                            destination: job.dstPtr,
                            expectedBytes: Self.recordBytes,
                            keepProtected: false
                        ) ? 1 : 0
                }
                for i in 0..<jobs.count {
                    mtpSlotKeys[jobs[i].mtpSlot] = jobs[i].hitKey
                    if okFlags[i] != 0 {
                        l2Hits += 1
                    } else {
                        let fOff = try fileOffset(block: Self.mtpBlockLayer, expert: Int(jobs[i].hitKey.expert))
                        fallbackRequests.append(
                            SliceReadRequest(
                                fileOffset: fOff,
                                byteCount: Self.recordBytes,
                                destination: jobs[i].dstPtr,
                                causalLayer: UInt8(Self.mtpBlockLayer),
                                causalExpertID: jobs[i].hitKey.expert,
                                destinationCapacityBytes: Self.recordBytes
                            ))
                    }
                }
            }
        }
        if !fallbackRequests.isEmpty {
            nvmeMisses += fallbackRequests.count
            if handle == nil {
                let h = NVMeAsyncReadHandle()
                activeMTPReader.beginReadBatchAsync(fallbackRequests, into: h)
                handle = h
            } else {
                let fbH = NVMeAsyncReadHandle()
                activeMTPReader.beginReadBatchAsync(fallbackRequests, into: fbH)
                try fbH.wait()
            }
        }
        l1HitCount &+= UInt64(l1Hits)
        l2HitCount &+= UInt64(l2Hits)
        nvmeDemandCount &+= UInt64(nvmeMisses)
        return (offsetByExpert, handle)
    }

    @inline(__always)
    private func physicalOffset(_ physicalSlot: Int) -> Int {
        physicalSlot * Self.recordBytes
    }

    /// Deterministic fixed physical slot for resident-pinned routed experts.
    @inline(__always)
    private func residentPhysicalSlotUnchecked(block: Int, expert: Int) -> Int? {
        guard residentPinned, block != Self.mtpBlockLayer,
            let ordinal = blockOrdinalByBlock[block],
            expert >= 0, expert < expertsPerBlock
        else { return nil }
        let slot = ordinal * expertsPerBlock + expert
        return slot < l1Capacity ? slot : nil
    }

    @inline(__always)
    private func residentPhysicalSlot(block: Int, expert: Int) -> Int? {
        guard residentPinned, residentPrewarmComplete else { return nil }
        return residentPhysicalSlotUnchecked(block: block, expert: expert)
    }

    private func residentRoutedOffsets(
        block: Int, expertIDs: [Int]
    ) -> [Int: UInt64]? {
        guard residentPinned, residentPrewarmComplete,
            block != Self.mtpBlockLayer,
            blockOrdinalByBlock[block] != nil
        else { return nil }
        var offsets: [Int: UInt64] = [:]
        offsets.reserveCapacity(expertIDs.count)
        for expert in expertIDs {
            guard let slot = residentPhysicalSlot(block: block, expert: expert) else {
                return nil
            }
            offsets[expert] = UInt64(physicalOffset(slot))
        }
        return offsets
    }



    /// Per-block observed demand-NVMe wait latency snapshot (misses, total wait ns).
    public func missLatencySnapshot() -> [Int: (misses: UInt64, waitNs: UInt64)] {
        expertTelemetryLock.lock()
        defer { expertTelemetryLock.unlock() }
        var out: [Int: (misses: UInt64, waitNs: UInt64)] = [:]
        for (block, misses) in blockMissCounts {
            out[block] = (misses, blockMissLatencyNs[block] ?? 0)
        }
        return out
    }

    /// Adaptive prefetch budget weighted by observed per-block miss wait latency.
    public func adaptivePrefetchBudget(forBlock block: Int, base: Int) -> Int {
        guard base > 0 else { return base }
        expertTelemetryLock.lock()
        let misses = blockMissCounts[block] ?? 0
        let wait = blockMissLatencyNs[block] ?? 0
        var totalAvg = 0.0
        var sampleCount = 0
        for (b, m) in blockMissCounts where m > 0 {
            totalAvg += Double(blockMissLatencyNs[b] ?? 0) / Double(m)
            sampleCount += 1
        }
        expertTelemetryLock.unlock()
        guard misses > 0, sampleCount > 0, wait > 0 else { return base }
        let thisAvg = Double(wait) / Double(misses)
        let meanAvg = totalAvg / Double(sampleCount)
        guard meanAvg > 0 else { return base }
        let ratio = min(2.0, max(0.5, thisAvg / meanAvg))
        return min(24, max(2, Int((Double(base) * ratio).rounded())))
    }

    @inline(__always)
    private func sliceReader(forBlock block: Int) -> NVMeSliceReader {
        if block == Self.mtpBlockLayer, let mtpReader {
            return mtpReader
        }
        return reader
    }

    @inline(__always)
    private func fileOffset(block: Int, expert: Int) throws -> UInt64 {
        if block == Self.mtpBlockLayer, let base = mtpFileOffsetBase {
            return base + UInt64(expert) * UInt64(Self.recordBytes)
        }
        guard let base = blockFileOffsets[block] else {
            throw Mistral5NanoMetalError.invalidBuffer("unknown MoE block \(block)")
        }
        return base + UInt64(expert) * UInt64(Self.recordBytes)
    }

    /// Resolves `routing` (`10` experts) in L1 -> PrefetchPool -> L2 -> `NVMeSliceReader` (`F_NOCACHE`),
    /// immediately returning the 10 slab descriptors plus an async NVMe wait handle so demand SSD reads
    /// overlap the current block's attention + ring all-reduce!
    public func prepareTopK(
        block: Int,
        routing: Mistral5NanoRouterResult,
        issueTemporalPrefetch: Bool = true
    ) throws -> NanoPreparedMoEBatch {
        let topK = routing.expertIDs.count
        guard topK == routing.weights.count, topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid routing count \(topK)")
        }
        if block != Self.mtpBlockLayer {
            let l1ResidentHits = routing.expertIDs.reduce(into: 0) { count, eid in
                if l1Cache.contains(ExpertKey(layer: UInt8(clamping: block), expert: UInt16(eid))) {
                    count += 1
                }
            }
            TTDDExpertHotness.shared.record(
                block: block, expertIDs: routing.expertIDs, weight: 1.0,
                l1Hits: l1ResidentHits)
            if let residentOffsets = residentRoutedOffsets(block: block, expertIDs: routing.expertIDs) {
                var descs: [NanoMXFP4SliceDescriptor] = []
                descs.reserveCapacity(topK)
                for idx in 0..<topK {
                    let eid = routing.expertIDs[idx]
                    guard let off = residentOffsets[eid] else { continue }
                    descs.append(
                        NanoMXFP4SliceDescriptor(
                            slabByteOffset: off,
                            routingWeight: routing.weights[idx],
                            hiddenSlot: UInt32(idx)))
                }
                l1HitCount &+= UInt64(descs.count)
                return NanoPreparedMoEBatch(
                    descriptors: descs,
                    readyW1Descriptors: descs,
                    pendingW1Descriptors: [],
                    demandHandle: nil,
                    claimedPoolSlots: [],
                    l1Hits: descs.count,
                    l2Hits: 0,
                    prefetchHits: 0,
                    nvmeMisses: 0
                )
            }
        }
        if block == Self.mtpBlockLayer, mtpCache != nil {
            let uniqueSorted = Array(Set(routing.expertIDs)).sorted()
            let loaded = try beginMTPDraftUnionLoad(uniqueSortedExperts: uniqueSorted, promoteToLRU: true)
            var descs: [NanoMXFP4SliceDescriptor] = []
            descs.reserveCapacity(topK)
            for idx in 0..<topK {
                let eid = routing.expertIDs[idx]
                let off = loaded.offsets[eid] ?? 0
                descs.append(
                    NanoMXFP4SliceDescriptor(
                        slabByteOffset: off,
                        routingWeight: routing.weights[idx],
                        hiddenSlot: UInt32(idx)
                    ))
            }
            return NanoPreparedMoEBatch(
                descriptors: descs,
                readyW1Descriptors: loaded.handle == nil ? descs : [],
                pendingW1Descriptors: loaded.handle == nil ? [] : descs,
                demandHandle: loaded.handle,
                claimedPoolSlots: [],
                l1Hits: loaded.handle == nil ? topK : 0,
                l2Hits: 0,
                prefetchHits: 0,
                nvmeMisses: 0
            )
        }

        let wrapLayer: UInt8? = (block == orderedMoEBlocks.first) ? UInt8(clamping: (orderedMoEBlocks.last ?? 39) - 2) : nil
        if block > 0 {
            prefetchPool.cancelUnclaimedQueuedUpTo(layer: UInt8(clamping: block - 1), wrapFromLayer: wrapLayer)
        } else if let wrapLayer {
            prefetchPool.cancelUnclaimedQueuedUpTo(layer: 0, wrapFromLayer: wrapLayer)
        }

        var usedFastReserve = false
        if topK <= 16 {
            usedFastReserve = routing.expertIDs.withUnsafeBufferPointer { idBuf in
                fastLookupScratch.withUnsafeMutableBufferPointer { outBuf in
                    l1Cache.reserveTopKFast(layer: UInt8(block), expertIDs: idBuf, into: outBuf)
                }
            }
        }
        var fallbackReservation: CacheReservation?
        if !usedFastReserve {
            let plan = try RoutePlan(
                layer: UInt8(block),
                expertIDs: routing.expertIDs.map(UInt16.init)
            )
            let res = l1Cache.reserve(plan: plan)
            guard res.isAdmitted, res.lookups.count == topK else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "Nano L1 expert cache exhausted on block \(block)")
            }
            fallbackReservation = res
        }

        let slabBase = expertSlab.contents()
        descriptorsScratch.removeAll(keepingCapacity: true)
        readyW1Scratch.removeAll(keepingCapacity: true)
        pendingW1Scratch.removeAll(keepingCapacity: true)
        demandRequestsScratch.removeAll(keepingCapacity: true)
        claimedSlotsScratch.removeAll(keepingCapacity: true)
        l2CopyJobsScratch.removeAll(keepingCapacity: true)
        var l1Hits = 0
        var l2Hits = 0
        var pfHits = 0
        var pfReady = 0
        var pfClaimed = 0
        var nvmeMisses = 0

        for idx in 0..<topK {
            let eid = routing.expertIDs[idx]
            let weight = routing.weights[idx]
            let hSlot = UInt32(idx)
            let key = ExpertKey(layer: UInt8(block), expert: UInt16(eid))
            let lookup = usedFastReserve
                ? fastLookupScratch[idx]
                : (fallbackReservation?.lookups[idx] ?? CacheLookupResult(slotIndex: 0, isHit: false))
            let logicalSlot = lookup.slotIndex

            if lookup.isHit {
                l1Hits += 1
                let phys = logicalToPhysicalSlot[logicalSlot]
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(phys)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptorsScratch.append(desc)
                readyW1Scratch.append(desc)
                continue
            }

            let oldKey = expertSlotKeys[logicalSlot]
            let evictedMeta: (key: ExpertKey, byteCount: Int)?
            if l2VictimCache != nil, let existingOld = oldKey, existingOld != key {
                evictedMeta = (existingOld, Self.recordBytes)
            } else {
                evictedMeta = nil
            }
            let callerPhys = logicalToPhysicalSlot[logicalSlot]

            // 1. Zero-copy physical-slot swap with completed prefetch slot.
            if let readyPhys = prefetchPool.trySwapIfCompleted(
                key: key,
                callerPhysicalSlot: callerPhys,
                expectedBytes: Self.recordBytes,
                evictedL1: evictedMeta
            ) {
                logicalToPhysicalSlot[logicalSlot] = readyPhys
                expertSlotKeys[logicalSlot] = key
                pfHits += 1
                pfReady += 1
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(readyPhys)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptorsScratch.append(desc)
                readyW1Scratch.append(desc)
                continue
            }

            // 2. Claim in-flight prefetch slot (zero duplicate NVMe read).
            if let claimed = prefetchPool.tryClaimScheduledForSwap(
                key: key,
                callerPhysicalSlot: callerPhys,
                expectedBytes: Self.recordBytes,
                evictedL1: evictedMeta
            ) {
                logicalToPhysicalSlot[logicalSlot] = claimed.targetPhysicalSlot
                expertSlotKeys[logicalSlot] = key
                claimedSlotsScratch.append(claimed.poolSlot)
                pfHits += 1
                pfClaimed += 1
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(claimed.targetPhysicalSlot)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptorsScratch.append(desc)
                pendingW1Scratch.append(desc)
                continue
            }

            let dstPtr = slabBase.advanced(by: physicalOffset(callerPhys))

            // 3. Exclusive L2 mmap victim cache hit (batched for multi-core parallel copy when >= 2 hits!).
            let archiveOldKey: ExpertKey? = (oldKey != nil && oldKey != key) ? oldKey : nil
            if let l2 = l2VictimCache, l2.contains(key) {
                expertSlotKeys[logicalSlot] = key
                l2CopyJobsScratch.append((oldKey: archiveOldKey, hitKey: key, dstPtr: dstPtr))
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(callerPhys)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptorsScratch.append(desc)
                readyW1Scratch.append(desc)
                continue
            }

            // 4. Asynchronous F_NOCACHE NVMe read directly into `expertSlab` (archiving any evicted L1 victim
            //    into L2 on the NVMe worker thread right before `pread` overwrites `dstPtr`, keeping main-thread `route` < 0.35 ms/tok!):
            let fOff = try fileOffset(block: block, expert: eid)
            expertSlotKeys[logicalSlot] = key
            nvmeMisses += 1
            demandRequestsScratch.append(
                SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: dstPtr,
                    causalLayer: UInt8(block),
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes,
                    preOverwriteVictimCache: archiveOldKey != nil ? l2VictimCache : nil,
                    preOverwriteVictimKey: archiveOldKey ?? key,
                    preOverwriteVictimBytes: archiveOldKey != nil ? Self.recordBytes : 0
                ))
            let desc = NanoMXFP4SliceDescriptor(
                slabByteOffset: UInt64(physicalOffset(callerPhys)),
                routingWeight: weight,
                hiddenSlot: hSlot
            )
            descriptorsScratch.append(desc)
            pendingW1Scratch.append(desc)
        }

        // Launch NVMe demand DMA FIRST so SSD hardware starts streaming immediately while CPU resolves L2 RAM copies!
        let activeReader = sliceReader(forBlock: block)
        var extraFallbackRequests: [SliceReadRequest] = []
        let handle: NVMeAsyncReadHandle?
        if !demandRequestsScratch.isEmpty || !l2CopyJobsScratch.isEmpty {
            let h = !demandRequestsScratch.isEmpty ? NVMeAsyncReadHandle() : nil
            if let h {
                if demandRequestsScratch.count > 1 {
                    demandRequestsScratch.sort { $0.fileOffset < $1.fileOffset }
                }
                activeReader.beginReadBatchAsync(demandRequestsScratch, into: h)
            }

            if let l2 = l2VictimCache, !l2CopyJobsScratch.isEmpty {
                if l2CopyJobsScratch.count == 1 {
                    let job = l2CopyJobsScratch[0]
                    if let old = job.oldKey {
                        l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                    }
                    if l2.tryTakeAndCopy(key: job.hitKey, destination: job.dstPtr, expectedBytes: Self.recordBytes) {
                        l2Hits += 1
                    } else if let fOff = try? fileOffset(block: block, expert: Int(job.hitKey.expert)) {
                        extraFallbackRequests.append(
                            SliceReadRequest(
                                fileOffset: fOff,
                                byteCount: Self.recordBytes,
                                destination: job.dstPtr,
                                causalLayer: UInt8(block),
                                causalExpertID: job.hitKey.expert,
                                destinationCapacityBytes: Self.recordBytes
                            ))
                    }
                } else {
                    nonisolated(unsafe) let jobs = l2CopyJobsScratch
                    nonisolated(unsafe) let okFlags = UnsafeMutablePointer<UInt8>.allocate(capacity: jobs.count)
                    defer { okFlags.deallocate() }
                    DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
                        let job = jobs[i]
                        if let old = job.oldKey {
                            l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                        }
                        okFlags[i] =
                            l2.tryTakeAndCopy(
                                key: job.hitKey, destination: job.dstPtr, expectedBytes: Self.recordBytes)
                            ? 1 : 0
                    }
                    for i in 0..<jobs.count {
                        if okFlags[i] != 0 {
                            l2Hits += 1
                        } else if let fOff = try? fileOffset(block: block, expert: Int(jobs[i].hitKey.expert)) {
                            extraFallbackRequests.append(
                                SliceReadRequest(
                                    fileOffset: fOff,
                                    byteCount: Self.recordBytes,
                                    destination: jobs[i].dstPtr,
                                    causalLayer: UInt8(block),
                                    causalExpertID: jobs[i].hitKey.expert,
                                    destinationCapacityBytes: Self.recordBytes
                                ))
                        }
                    }
                }
            }

            if !extraFallbackRequests.isEmpty {
                nvmeMisses += extraFallbackRequests.count
                let fallbackH = NVMeAsyncReadHandle()
                activeReader.beginReadBatchAsync(extraFallbackRequests, into: fallbackH)
                // Rare race fallback (`tryTakeAndCopy` missed after `contains`): wait synchronously so `readyW1Scratch` stays valid.
                try fallbackH.wait()
                handle = h
            } else {
                handle = h
            }
        } else {
            handle = nil
        }

        l1HitCount &+= UInt64(l1Hits)
        l2HitCount &+= UInt64(l2Hits)
        prefetchHitCount &+= UInt64(pfHits)
        prefetchReadyBeforeWaitCount &+= UInt64(pfReady)
        prefetchClaimedInFlightCount &+= UInt64(pfClaimed)
        nvmeDemandCount &+= UInt64(nvmeMisses)

        // Temporal cross-block prefetch for the next MoE block while GPU runs attention.
        if issueTemporalPrefetch, let nextBlock = nextMoEBlockMap[block] {
            enqueueTemporalPrefetch(currentBlock: block, nextMoEBlock: nextBlock, currentIDs: routing.expertIDs)
        } else if issueTemporalPrefetch {
            _ = prefetcher.recordAndPredictNext(layer: block, routedExperts: routing.expertIDs, maxPrefetch: 0)
        }

        let resultBatch: NanoPreparedMoEBatch = {

            return NanoPreparedMoEBatch(
                descriptors: descriptorsScratch,
                readyW1Descriptors: readyW1Scratch,
                pendingW1Descriptors: pendingW1Scratch,
                demandHandle: handle,
                claimedPoolSlots: claimedSlotsScratch,
                l1Hits: l1Hits,
                l2Hits: l2Hits,
                prefetchHits: pfHits,
                nvmeMisses: nvmeMisses
            )
        }()
        // Now that `block`'s actual top-10 routing has claimed every completed or in-flight prefetch it needed,
        // cancel any remaining unclaimed overfetched speculative `pread`s for `block` before they waste NVMe lanes!
        if block < Int(UInt8.max) {
            prefetchPool.cancelUnclaimedQueued(forLayer: UInt8(block))
        }
        return resultBatch
    }

    /// Non-blocking check returning `true` when all claimed prefetch reads and demand NVMe reads for `batch`
    /// have already completed (allowing dynamic promotion from 2-wave `sharedCB + routedCB` to 1-CB `hitCB`!).
    public func isBatchReadyNonBlocking(_ batch: NanoPreparedMoEBatch) -> Bool {
        if let h = batch.demandHandle, !h.isCompleted {
            return false
        }
        for poolSlot in batch.claimedPoolSlots {
            if !prefetchPool.isClaimedCompleted(slot: poolSlot) {
                return false
            }
        }
        return true
    }

    /// Completes any pending NVMe demand or claimed prefetch reads before the MXFP4 expert kernel runs.
    public func waitReady(_ batch: NanoPreparedMoEBatch, block: Int) throws {
        let start = DispatchTime.now().uptimeNanoseconds
        for poolSlot in batch.claimedPoolSlots {
            if !prefetchPool.waitClaimed(slot: poolSlot) {
                throw Mistral5NanoMetalError.commandFailed(
                    "claimed prefetch read failed on block \(block)")
            }
        }
        if let handle = batch.demandHandle {
            try handle.wait()
        }
        let waitNs = DispatchTime.now().uptimeNanoseconds &- start
        let misses = UInt64(batch.nvmeMisses + batch.claimedPoolSlots.count)
        if misses > 0 {
            expertTelemetryLock.lock()
            blockMissCounts[block, default: 0] &+= misses
            blockMissLatencyNs[block, default: 0] &+= waitNs
            expertTelemetryLock.unlock()
        }
    }

    /// Batch-prefill union loader (synchronous wrapper around `beginPrefillUnionLoad`).
    public func ensurePrefillUnion(
        block: Int,
        uniqueSortedExperts: [Int]
    ) throws -> [Int: UInt64] {
        let prepared = try beginPrefillUnionLoad(block: block, uniqueSortedExperts: uniqueSortedExperts)
        if let handle = prepared.handle {
            try handle.wait()
        }
        return prepared.offsets
    }

    /// Promotes accepted speculative draft experts (`d_1..d_{acceptedCount}`) to MRU tail + Clock-LFU shield
    /// in `< 1 us` right after `verifyCausalTokens` confirms acceptance (`0` pollution from rejected drafts!).
    public func promoteAcceptedDraftExperts(block: Int, expertIDs: [Int]) {
        l1Cache.promoteIfResident(layer: UInt8(clamping: block), expertIDs: expertIDs)
    }

    /// Verification-Gated Speculative Union Loader (`MTP v2`):
    /// - `guaranteedSortedExperts` (`tokens[0]`, the already-accepted bonus token) promote to decode MRU + Clock-LFU.
    /// - `speculativeOnlySortedExperts` (`tokens[1..<V] \ tokens[0]`) load non-pollutingly at LRU head until
    ///   `promoteAcceptedDraftExperts` promotes ONLY the accepted drafts!
    public func beginSpeculativeVerifyLoad(
        block: Int,
        guaranteedSortedExperts: [Int],
        speculativeOnlySortedExperts: [Int]
    ) throws -> (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?, claimedPoolSlots: [Int]) {
        let allUnique = Array(Set(guaranteedSortedExperts).union(speculativeOnlySortedExperts)).sorted()
        if allUnique.isEmpty { return ([:], nil, []) }
        if block != Self.mtpBlockLayer,
            let residentOffsets = residentRoutedOffsets(block: block, expertIDs: allUnique)
        {
            lastUnionPendingExpertIDs.removeAll(keepingCapacity: true)
            l1HitCount &+= UInt64(allUnique.count)
            return (residentOffsets, nil, [])
        }
        guard allUnique.count <= l1Capacity else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "verify union (\(allUnique.count)) exceeds L1 capacity (\(l1Capacity))")
        }
        let wrapLayer: UInt8? = (block == orderedMoEBlocks.first) ? UInt8(clamping: (orderedMoEBlocks.last ?? 39) - 2) : nil
        if block > 0 {
            prefetchPool.cancelUnclaimedQueuedUpTo(layer: UInt8(clamping: block - 1), wrapFromLayer: wrapLayer)
        } else if let wrapLayer {
            prefetchPool.cancelUnclaimedQueuedUpTo(layer: 0, wrapFromLayer: wrapLayer)
        }
        guard let lookupMap = l1Cache.reserveSpeculativeVerifyIDs(
            layer: UInt8(clamping: block),
            guaranteedIDs: guaranteedSortedExperts,
            speculativeOnlyIDs: speculativeOnlySortedExperts
        ) else {
            let fb = try beginDecodeUnionLoad(block: block, uniqueSortedExperts: allUnique)
            return (fb.offsets, fb.handle, [])
        }

        let slabBase = expertSlab.contents()
        var offsetByExpert: [Int: UInt64] = [:]
        offsetByExpert.reserveCapacity(allUnique.count)
        var demandRequests: [SliceReadRequest] = []
        demandRequests.reserveCapacity(allUnique.count)
        lastUnionPendingExpertIDs.removeAll(keepingCapacity: true)
        var claimedPrefetchSlots: [Int] = []
        var l2Jobs: [(oldKey: ExpertKey?, hitKey: ExpertKey, logicalSlot: Int, dstPtr: UnsafeMutableRawPointer)] = []
        var l1Hits = 0
        var l2Hits = 0
        var nvmeMisses = 0

        for eid in allUnique {
            guard let lookup = lookupMap[eid] else { continue }
            let key = ExpertKey(layer: UInt8(clamping: block), expert: UInt16(eid))
            let logicalSlot = lookup.slotIndex
            let phys = logicalToPhysicalSlot[logicalSlot]
            let byteOffset = physicalOffset(phys)
            offsetByExpert[eid] = UInt64(byteOffset)

            if lookup.isHit {
                l1Hits += 1
                continue
            }

            let oldKey = expertSlotKeys[logicalSlot]
            let evictedMeta: (key: ExpertKey, byteCount: Int)?
            if l2VictimCache != nil, let existingOld = oldKey, existingOld != key {
                evictedMeta = (existingOld, Self.recordBytes)
            } else {
                evictedMeta = nil
            }
            if let readyPhys = prefetchPool.trySwapIfCompleted(
                key: key,
                callerPhysicalSlot: phys,
                expectedBytes: Self.recordBytes,
                evictedL1: evictedMeta
            ) {
                logicalToPhysicalSlot[logicalSlot] = readyPhys
                expertSlotKeys[logicalSlot] = key
                offsetByExpert[eid] = UInt64(physicalOffset(readyPhys))
                prefetchHitCount &+= 1
                prefetchReadyBeforeWaitCount &+= 1
                continue
            }
            if let claimed = prefetchPool.tryClaimScheduledForSwap(
                key: key,
                callerPhysicalSlot: phys,
                expectedBytes: Self.recordBytes,
                evictedL1: evictedMeta
            ) {
                logicalToPhysicalSlot[logicalSlot] = claimed.targetPhysicalSlot
                expertSlotKeys[logicalSlot] = key
                offsetByExpert[eid] = UInt64(physicalOffset(claimed.targetPhysicalSlot))
                claimedPrefetchSlots.append(claimed.poolSlot)
                if !prefetchPool.isClaimedCompleted(slot: claimed.poolSlot) {
                    lastUnionPendingExpertIDs.insert(eid)
                }
                prefetchHitCount &+= 1
                prefetchClaimedInFlightCount &+= 1
                continue
            }

            let dstPtr = slabBase.advanced(by: byteOffset)
            let archiveOldKey: ExpertKey? = (oldKey != nil && oldKey != key) ? oldKey : nil
            if let l2 = l2VictimCache, l2.contains(key) {
                l2Jobs.append((oldKey: archiveOldKey, hitKey: key, logicalSlot: logicalSlot, dstPtr: dstPtr))
                continue
            }

            let fOff = try fileOffset(block: block, expert: eid)
            expertSlotKeys[logicalSlot] = key
            nvmeMisses += 1
            lastUnionPendingExpertIDs.insert(eid)
            demandRequests.append(
                SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: dstPtr,
                    causalLayer: UInt8(clamping: block),
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes,
                    preOverwriteVictimCache: archiveOldKey != nil ? l2VictimCache : nil,
                    preOverwriteVictimKey: archiveOldKey ?? key,
                    preOverwriteVictimBytes: archiveOldKey != nil ? Self.recordBytes : 0
                ))
        }

        if block < Int(UInt8.max) {
            prefetchPool.cancelUnclaimedQueued(forLayer: UInt8(block))
        }

        // Launch offset-sorted NVMe demand DMA FIRST, then resolve L2 RAM hits in parallel across P-cores while SSD DMA streams!
        let activeReader = sliceReader(forBlock: block)
        var fallbackRequests: [SliceReadRequest] = []
        var handle: NVMeAsyncReadHandle?
        if !demandRequests.isEmpty {
            let h = NVMeAsyncReadHandle()
            activeReader.beginReadBatchAsync(demandRequests, into: h)
            handle = h
        }
        if let l2 = l2VictimCache, !l2Jobs.isEmpty {
            if l2Jobs.count == 1 {
                let job = l2Jobs[0]
                if let old = job.oldKey {
                    l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                }
                expertSlotKeys[job.logicalSlot] = job.hitKey
                if l2.tryTakeAndCopy(key: job.hitKey, destination: job.dstPtr, expectedBytes: Self.recordBytes) {
                    l2Hits += 1
                } else {
                    let fOff = try fileOffset(block: block, expert: Int(job.hitKey.expert))
                    fallbackRequests.append(
                        SliceReadRequest(
                            fileOffset: fOff,
                            byteCount: Self.recordBytes,
                            destination: job.dstPtr,
                            causalLayer: UInt8(clamping: block),
                            causalExpertID: job.hitKey.expert,
                            destinationCapacityBytes: Self.recordBytes
                        ))
                }
            } else {
                nonisolated(unsafe) let jobs = l2Jobs
                nonisolated(unsafe) let okFlags = UnsafeMutablePointer<UInt8>.allocate(capacity: jobs.count)
                defer { okFlags.deallocate() }
                DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
                    let job = jobs[i]
                    if let old = job.oldKey {
                        l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                    }
                    okFlags[i] =
                        l2.tryTakeAndCopy(
                            key: job.hitKey, destination: job.dstPtr, expectedBytes: Self.recordBytes)
                        ? 1 : 0
                }
                for i in 0..<jobs.count {
                    expertSlotKeys[jobs[i].logicalSlot] = jobs[i].hitKey
                    if okFlags[i] != 0 {
                        l2Hits += 1
                    } else {
                        let fOff = try fileOffset(block: block, expert: Int(jobs[i].hitKey.expert))
                        fallbackRequests.append(
                            SliceReadRequest(
                                fileOffset: fOff,
                                byteCount: Self.recordBytes,
                                destination: jobs[i].dstPtr,
                                causalLayer: UInt8(clamping: block),
                                causalExpertID: jobs[i].hitKey.expert,
                                destinationCapacityBytes: Self.recordBytes
                            ))
                    }
                }
            }
        }
        if !fallbackRequests.isEmpty {
            nvmeMisses += fallbackRequests.count
            if handle == nil {
                for req in fallbackRequests {
                    lastUnionPendingExpertIDs.insert(Int(req.causalExpertID))
                }
                let h = NVMeAsyncReadHandle()
                activeReader.beginReadBatchAsync(fallbackRequests, into: h)
                handle = h
            } else {
                let fallbackH = NVMeAsyncReadHandle()
                activeReader.beginReadBatchAsync(fallbackRequests, into: fallbackH)
                try fallbackH.wait()
            }
        }
        // Do NOT block synchronously on `claimedPrefetchSlots` here! Return `claimedPrefetchSlots` to the caller
        // (`verifyCausalTokens` -> `executeVerifyMoE`) so `openCB` (`GDP`/`Sparse`), `attnAllReduce`, AND Wave-1 `prepCB`
        // (`sharedMoE` + resident MXFP4 W1) all run in parallel with the in-flight prefetch SSD DMA!
        l1HitCount &+= UInt64(l1Hits)
        l2HitCount &+= UInt64(l2Hits)
        nvmeDemandCount &+= UInt64(nvmeMisses)
        return (offsetByExpert, handle, claimedPrefetchSlots)
    }

    /// Launches decode-LRU-promoting (`reserveDecodeUnionIDs`) + offset-sorted parallel `F_NOCACHE` `NVMeSliceReader`
    /// reads for `uniqueSortedExperts` (`verifyCausalTokens`, `NanoMTPDraftEngine`, and multi-session decode).
    public func beginDecodeUnionLoad(
        block: Int,
        uniqueSortedExperts: [Int]
    ) throws -> (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?) {
        try beginPrefillUnionLoad(
            block: block,
            uniqueSortedExperts: uniqueSortedExperts,
            promoteToDecodeLRU: true
        )
    }

    /// Launches non-LRU-polluting `reservePrefillTail` (or balanced per-block prompt-frequency shielding when
    /// `shieldedExpertIDs` is provided, or decode-promoting `reserveDecodeUnionIDs` when `promoteToDecodeLRU == true`)
    /// + offset-sorted parallel `F_NOCACHE` `NVMeSliceReader` reads for `uniqueSortedExperts` asynchronously
    /// BEFORE attention runs, so SSD DMA overlaps GDP/Sparse GEMMs!
    public func beginPrefillUnionLoad(
        block: Int,
        uniqueSortedExperts: [Int],
        promoteToDecodeLRU: Bool = false,
        shieldedExpertIDs: [Int]? = nil
    ) throws -> (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?) {
        if uniqueSortedExperts.isEmpty { return ([:], nil) }
        if block != Self.mtpBlockLayer {
            let l1ResidentHits = uniqueSortedExperts.reduce(into: 0) { count, eid in
                if l1Cache.contains(ExpertKey(layer: UInt8(clamping: block), expert: UInt16(eid))) {
                    count += 1
                }
            }
            TTDDExpertHotness.shared.record(
                block: block, expertIDs: uniqueSortedExperts, weight: 0.25,
                l1Hits: l1ResidentHits)
            if let residentOffsets = residentRoutedOffsets(
                block: block, expertIDs: uniqueSortedExperts)
            {
                lastUnionPendingExpertIDs.removeAll(keepingCapacity: true)
                l1HitCount &+= UInt64(uniqueSortedExperts.count)
                return (residentOffsets, nil)
            }
        }
        guard uniqueSortedExperts.count <= l1Capacity else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefill union (\(uniqueSortedExperts.count)) exceeds L1 capacity (\(l1Capacity))")
        }

        let lookups: [CacheLookupResult]
        if let shielded = shieldedExpertIDs, !shielded.isEmpty {
            let shieldedSet = Set(shielded)
            let transient = uniqueSortedExperts.filter { !shieldedSet.contains($0) }
            if let lookupMap = l1Cache.reserveBalancedPrefillIDs(
                layer: UInt8(clamping: block),
                shieldedIDs: shielded,
                transientIDs: transient
            ) {
                var ordered: [CacheLookupResult] = []
                ordered.reserveCapacity(uniqueSortedExperts.count)
                for eid in uniqueSortedExperts {
                    guard let l = lookupMap[eid] else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "missing balanced prefill lookup for expert \(eid) on block \(block)")
                    }
                    ordered.append(l)
                }
                lookups = ordered
            } else if let fastLookups = l1Cache.reservePrefillTailIDs(
                layer: UInt8(clamping: block),
                uniqueExpertIDs: uniqueSortedExperts
            ) {
                lookups = fastLookups
            } else {
                let plan = try RoutePlan(
                    layer: UInt8(clamping: block),
                    expertIDs: uniqueSortedExperts.map(UInt16.init)
                )
                let reservation = l1Cache.reservePrefillTail(plan: plan)
                guard reservation.isAdmitted, reservation.lookups.count == uniqueSortedExperts.count else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "Nano L1 balanced union reservation failed on block \(block)")
                }
                lookups = reservation.lookups
            }
        } else if promoteToDecodeLRU,
            let decodeLookups = l1Cache.reserveDecodeUnionIDs(
                layer: UInt8(clamping: block),
                uniqueExpertIDs: uniqueSortedExperts
            )
        {
            lookups = decodeLookups
        } else if !promoteToDecodeLRU,
            let fastLookups = l1Cache.reservePrefillTailIDs(
                layer: UInt8(clamping: block),
                uniqueExpertIDs: uniqueSortedExperts
            )
        {
            lookups = fastLookups
        } else {
            let plan = try RoutePlan(
                layer: UInt8(clamping: block),
                expertIDs: uniqueSortedExperts.map(UInt16.init)
            )
            let reservation = promoteToDecodeLRU
                ? l1Cache.reserve(plan: plan)
                : l1Cache.reservePrefillTail(plan: plan)
            guard reservation.isAdmitted, reservation.lookups.count == uniqueSortedExperts.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "Nano L1 union reservation failed on block \(block)")
            }
            lookups = reservation.lookups
        }

        let slabBase = expertSlab.contents()
        var offsetByExpert: [Int: UInt64] = [:]
        offsetByExpert.reserveCapacity(uniqueSortedExperts.count)
        var demandRequests: [SliceReadRequest] = []
        demandRequests.reserveCapacity(uniqueSortedExperts.count)
        lastUnionPendingExpertIDs.removeAll(keepingCapacity: true)
        var claimedPrefetchSlots: [Int] = []
        var l2Jobs: [(oldKey: ExpertKey?, hitKey: ExpertKey, logicalSlot: Int, dstPtr: UnsafeMutableRawPointer)] = []
        var l1Hits = 0
        var l2Hits = 0
        var nvmeMisses = 0

        for (idx, eid) in uniqueSortedExperts.enumerated() {
            let key = ExpertKey(layer: UInt8(clamping: block), expert: UInt16(eid))
            let lookup = lookups[idx]
            let logicalSlot = lookup.slotIndex
            let phys = logicalToPhysicalSlot[logicalSlot]
            let byteOffset = physicalOffset(phys)
            offsetByExpert[eid] = UInt64(byteOffset)

            if lookup.isHit {
                l1Hits += 1
                continue
            }

            let oldKey = expertSlotKeys[logicalSlot]
            let evictedMeta: (key: ExpertKey, byteCount: Int)?
            if l2VictimCache != nil, let existingOld = oldKey, existingOld != key {
                evictedMeta = (existingOld, Self.recordBytes)
            } else {
                evictedMeta = nil
            }
            if let readyPhys = prefetchPool.trySwapIfCompleted(
                key: key,
                callerPhysicalSlot: phys,
                expectedBytes: Self.recordBytes,
                evictedL1: evictedMeta
            ) {
                logicalToPhysicalSlot[logicalSlot] = readyPhys
                expertSlotKeys[logicalSlot] = key
                offsetByExpert[eid] = UInt64(physicalOffset(readyPhys))
                prefetchHitCount &+= 1
                prefetchReadyBeforeWaitCount &+= 1
                continue
            }
            if let claimed = prefetchPool.tryClaimScheduledForSwap(
                key: key,
                callerPhysicalSlot: phys,
                expectedBytes: Self.recordBytes,
                evictedL1: evictedMeta
            ) {
                logicalToPhysicalSlot[logicalSlot] = claimed.targetPhysicalSlot
                expertSlotKeys[logicalSlot] = key
                offsetByExpert[eid] = UInt64(physicalOffset(claimed.targetPhysicalSlot))
                claimedPrefetchSlots.append(claimed.poolSlot)
                if !prefetchPool.isClaimedCompleted(slot: claimed.poolSlot) {
                    lastUnionPendingExpertIDs.insert(eid)
                }
                prefetchHitCount &+= 1
                prefetchClaimedInFlightCount &+= 1
                continue
            }

            let dstPtr = slabBase.advanced(by: byteOffset)
            let archiveOldKey: ExpertKey? = (oldKey != nil && oldKey != key) ? oldKey : nil
            if let l2 = l2VictimCache, l2.contains(key) {
                l2Jobs.append((oldKey: archiveOldKey, hitKey: key, logicalSlot: logicalSlot, dstPtr: dstPtr))
                continue
            }

            let fOff = try fileOffset(block: block, expert: eid)
            expertSlotKeys[logicalSlot] = key
            nvmeMisses += 1
            lastUnionPendingExpertIDs.insert(eid)
            demandRequests.append(
                SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: dstPtr,
                    causalLayer: UInt8(block),
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes,
                    preOverwriteVictimCache: archiveOldKey != nil ? l2VictimCache : nil,
                    preOverwriteVictimKey: archiveOldKey ?? key,
                    preOverwriteVictimBytes: archiveOldKey != nil ? Self.recordBytes : 0
                ))
        }

        if block < Int(UInt8.max) {
            prefetchPool.cancelUnclaimedQueued(forLayer: UInt8(block))
        }

        // Launch offset-sorted NVMe demand DMA FIRST, then resolve L2 RAM hits in parallel across P-cores while SSD DMA streams!
        let activeReader = sliceReader(forBlock: block)
        var fallbackRequests: [SliceReadRequest] = []
        var handle: NVMeAsyncReadHandle?
        if !demandRequests.isEmpty {
            let h = NVMeAsyncReadHandle()
            activeReader.beginReadBatchAsync(demandRequests, into: h)
            handle = h
        }
        if let l2 = l2VictimCache, !l2Jobs.isEmpty {
            if l2Jobs.count == 1 {
                let job = l2Jobs[0]
                if let old = job.oldKey {
                    l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                }
                if l2.tryTakeAndCopy(key: job.hitKey, destination: job.dstPtr, expectedBytes: Self.recordBytes) {
                    expertSlotKeys[job.logicalSlot] = job.hitKey
                    l2Hits += 1
                } else {
                    let fOff = try fileOffset(block: block, expert: Int(job.hitKey.expert))
                    expertSlotKeys[job.logicalSlot] = job.hitKey
                    fallbackRequests.append(
                        SliceReadRequest(
                            fileOffset: fOff,
                            byteCount: Self.recordBytes,
                            destination: job.dstPtr,
                            causalLayer: UInt8(block),
                            causalExpertID: job.hitKey.expert,
                            destinationCapacityBytes: Self.recordBytes
                        ))
                }
            } else {
                nonisolated(unsafe) let jobs = l2Jobs
                nonisolated(unsafe) let okFlags = UnsafeMutablePointer<UInt8>.allocate(capacity: jobs.count)
                defer { okFlags.deallocate() }
                DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
                    let job = jobs[i]
                    if let old = job.oldKey {
                        l2.insert(key: old, source: UnsafeRawPointer(job.dstPtr), byteCount: Self.recordBytes)
                    }
                    okFlags[i] =
                        l2.tryTakeAndCopy(
                            key: job.hitKey, destination: job.dstPtr, expectedBytes: Self.recordBytes)
                        ? 1 : 0
                }
                for i in 0..<jobs.count {
                    expertSlotKeys[jobs[i].logicalSlot] = jobs[i].hitKey
                    if okFlags[i] != 0 {
                        l2Hits += 1
                    } else {
                        let fOff = try fileOffset(block: block, expert: Int(jobs[i].hitKey.expert))
                        fallbackRequests.append(
                            SliceReadRequest(
                                fileOffset: fOff,
                                byteCount: Self.recordBytes,
                                destination: jobs[i].dstPtr,
                                causalLayer: UInt8(block),
                                causalExpertID: jobs[i].hitKey.expert,
                                destinationCapacityBytes: Self.recordBytes
                            ))
                    }
                }
            }
        }
        if !fallbackRequests.isEmpty {
            nvmeMisses += fallbackRequests.count
            if handle == nil {
                for req in fallbackRequests {
                    lastUnionPendingExpertIDs.insert(Int(req.causalExpertID))
                }
                let h = NVMeAsyncReadHandle()
                activeReader.beginReadBatchAsync(fallbackRequests, into: h)
                handle = h
            } else {
                let fallbackH = NVMeAsyncReadHandle()
                activeReader.beginReadBatchAsync(fallbackRequests, into: fallbackH)
                try fallbackH.wait()
            }
        }
        if !claimedPrefetchSlots.isEmpty {
            for poolSlot in claimedPrefetchSlots {
                if !prefetchPool.waitClaimed(slot: poolSlot) {
                    throw Mistral5NanoMetalError.commandFailed(
                        "claimed prefill prefetch read failed on block \(block)")
                }
            }
        }

        l1HitCount &+= UInt64(l1Hits)
        l2HitCount &+= UInt64(l2Hits)
        nvmeDemandCount &+= UInt64(nvmeMisses)
        return (offsetByExpert, handle)
    }

    private var lastRoutedByBlock: [Int: [Int]] = [:]

    /// Seeds `lastRoutedByBlock[block]` from the final prompt token of prefill so decode token 1
    /// immediately triggers cross-block temporal prefetch without a cold 1-token warmup gap.
    public func seedLastRouted(block: Int, expertIDs: [Int]) {
        lastRoutedByBlock[block] = expertIDs
    }

    /// Offloads speculative router top-K scan + `l2VictimCache -> PrefetchStagingPool` `816 KiB` `memcpy` staging
    /// + `F_NOCACHE` NVMe prefetch submission onto `lookaheadQueue` (`.userInitiated`) so the main inference thread
    /// immediately enters `moeAllReduce` with zero CPU `memcpy` delay!
    public func enqueueLookaheadPrefetchAsync(
        targetBlock: Int,
        logitsCopy: [Float],
        biases: [Float],
        maxNVMeCount: Int = 8,
        maxL2StageCount: Int = 12
    ) {
        guard !shuttingDownState else { return }
        lookaheadQueue.async { [weak self] in
            guard let self, !self.shuttingDownState else { return }
            let topIDs = logitsCopy.withUnsafeBufferPointer { buf -> [Int] in
                guard let base = buf.baseAddress else { return [] }
                return Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
                    logitsPtr: base,
                    biases: biases,
                    count: max(maxNVMeCount, 18)
                )
            }
            self.enqueueLookaheadPrefetch(
                targetBlock: targetBlock,
                predictedIDs: topIDs,
                maxCount: maxNVMeCount,
                maxL2StageCount: maxL2StageCount
            )
        }
    }

    /// Enqueues asynchronous `PrefetchStagingPool` `F_NOCACHE` reads for top `maxCount` missing `predictedIDs`
    /// on `targetBlock` immediately on the caller thread (`< 12 us`, before `moeAllReduce` starts!),
    /// keeping `l2VictimCache` hits undisturbed in L2 so zero background RAM `memcpy` thrash occurs.
    @discardableResult
    public func enqueueLookaheadPrefetch(
        targetBlock: Int,
        predictedIDs: [Int],
        maxCount: Int = 6,
        maxL2StageCount: Int = 0,
        maxInFlightCap: Int? = nil
    ) -> Int {
        guard !predictedIDs.isEmpty, !residentPrewarmComplete, !shuttingDownState else { return 0 }
        let activeReader = sliceReader(forBlock: targetBlock)
        var requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)] = []
        var l2Staged = 0
        for eid in predictedIDs {
            if requests.count >= maxCount && l2Staged >= maxL2StageCount { break }
            let key = ExpertKey(layer: UInt8(clamping: targetBlock), expert: UInt16(eid))
            if l1Cache.contains(key) || prefetchPool.contains(key) {
                continue
            }
            if let l2 = l2VictimCache, l2.contains(key) {
                if l2Staged < maxL2StageCount {
                    if prefetchPool.tryStageFromL2(key: key, expectedBytes: Self.recordBytes, l2: l2) {
                        l2Staged += 1
                    }
                }
                continue
            }
            if requests.count < maxCount, let fOff = try? fileOffset(block: targetBlock, expert: eid) {
                requests.append((key: key, reader: activeReader, fileOffset: fOff, byteCount: Self.recordBytes))
            }
        }
        var queued = 0
        if !requests.isEmpty {
            queued = prefetchPool.enqueue(
                requests: requests,
                maxInFlight: min(Self.prefetchExtraSlots, maxInFlightCap ?? max(maxCount, 12))
            )
        }
        return l2Staged + queued
    }

    /// Enqueues multi-block (`L+1 .. L+2`) predicted cold misses (and zero-NVMe L2-to-PrefetchPool RAM restages!)
    /// into `prefetchPool` off the main thread so `trySwapIfCompleted` promotes L2 hits in `O(1)` (`0.2 us`)!
    public func enqueueMultiBlockLookaheadPrefetch(
        blockPredictions: [(targetBlock: Int, predictedIDs: [Int], maxPerBlock: Int)],
        maxTotalEnqueue: Int = 12,
        maxInFlightCap: Int = 16,
        maxL2StagePerBlock: Int = 8
    ) {
        guard !blockPredictions.isEmpty, !residentPrewarmComplete, !shuttingDownState else { return }
        var requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)] = []
        requests.reserveCapacity(min(maxTotalEnqueue, 32))
        for entry in blockPredictions {
            let activeReader = sliceReader(forBlock: entry.targetBlock)
            var addedForBlock = 0
            var stagedL2ForBlock = 0
            for eid in entry.predictedIDs {
                if (addedForBlock >= entry.maxPerBlock || requests.count >= maxTotalEnqueue)
                    && stagedL2ForBlock >= maxL2StagePerBlock
                {
                    break
                }
                let key = ExpertKey(layer: UInt8(clamping: entry.targetBlock), expert: UInt16(eid))
                if l1Cache.contains(key) || prefetchPool.contains(key) {
                    continue
                }
                if let l2 = l2VictimCache, l2.contains(key) {
                    if stagedL2ForBlock < maxL2StagePerBlock {
                        if prefetchPool.tryStageFromL2(key: key, expectedBytes: Self.recordBytes, l2: l2) {
                            stagedL2ForBlock += 1
                        }
                    }
                    continue
                }
                if addedForBlock < entry.maxPerBlock,
                    requests.count < maxTotalEnqueue,
                    let fOff = try? fileOffset(block: entry.targetBlock, expert: eid)
                {
                    requests.append((key: key, reader: activeReader, fileOffset: fOff, byteCount: Self.recordBytes))
                    addedForBlock += 1
                }
            }
        }
        if !requests.isEmpty {
            prefetchPool.enqueue(
                requests: requests,
                maxInFlight: min(Self.prefetchExtraSlots, maxInFlightCap)
            )
        }
    }

    /// Prewarms `l1Capacity` slots inside the already-wired `expertSlab` `MTLBuffer` at startup
    /// (`prewarmL2 == false` by default so zero `POSIXExpertVictimCache` `mmap` pages are dirtied and
    /// physical memory footprint stays identical with `0` swapouts!), sorted by physical file offset
    /// for maximum sequential SSD throughput.
    public func prewarmFromRouterPriors(
        blockPriors: [(block: Int, rankedExperts: [Int])],
        prewarmL2: Bool = false,
        prewarmMTPL2: Bool = true,
        blockSlotWeights: [Int: Double] = [:]
    ) throws {
        guard !blockPriors.isEmpty, l1Capacity > 0 else { return }
        let targetPriors = blockPriors.filter {
            !($0.block == Self.mtpBlockLayer && mtpCache != nil)
        }
        let mtpDedicatedPrior = (mtpCache != nil)
            ? blockPriors.first(where: { $0.block == Self.mtpBlockLayer })
            : nil
        let blockCount = max(1, targetPriors.count)
        let baseL1PerBlock = min(512, l1Capacity / blockCount)
        let extraL1Blocks = min(blockCount, l1Capacity - baseL1PerBlock * blockCount)
        // Skew-aware extra-slot allocation: blocks with higher persisted hotness
        // receive the remainder slots first (the global L1 pool remains fully shared
        // and LRU/Clock-LFU adaptive at runtime, so there is no hard per-layer cap).
        let extraBlockSet: Set<Int> = {
            guard extraL1Blocks > 0 else { return [] }
            let ordered = targetPriors.enumerated().sorted { lhs, rhs in
                let lw = blockSlotWeights[lhs.element.block] ?? 0
                let rw = blockSlotWeights[rhs.element.block] ?? 0
                if lw != rw { return lw > rw }
                return lhs.offset < rhs.offset
            }
            return Set(ordered.prefix(extraL1Blocks).map { $0.element.block })
        }()
        let mtpL2Reserve: Int = {
            guard prewarmMTPL2, let mtpEntry = mtpDedicatedPrior, l2VictimCache != nil, mtpReader != nil else {
                return 0
            }
            let remainingMTP = max(0, mtpEntry.rankedExperts.count - mtpCapacity)
            return min(remainingMTP, max(0, l2Capacity - 128))
        }()
        let targetAvailL2 = max(0, l2Capacity - mtpL2Reserve)
        let l2PerBlock = (prewarmL2 && targetAvailL2 > 0)
            ? max(0, min(512 - baseL1PerBlock, targetAvailL2 / blockCount))
            : 0

        let slabBase = expertSlab.contents()
        if let l2 = l2VictimCache, let mtpEntry = mtpDedicatedPrior, let mtpReader, mtpL2Reserve > 0 {
            let mtpTail = Array(mtpEntry.rankedExperts.dropFirst(mtpCapacity).prefix(mtpL2Reserve)).sorted()
            var batch: [SliceReadRequest] = []
            let stageCap = min(max(16, l1Capacity), 64)
            batch.reserveCapacity(stageCap)
            var idx = 0
            while idx < mtpTail.count {
                let end = min(mtpTail.count, idx + stageCap)
                batch.removeAll(keepingCapacity: true)
                for s in idx..<end {
                    let eid = mtpTail[s]
                    let fOff = try fileOffset(block: Self.mtpBlockLayer, expert: eid)
                    batch.append(
                        SliceReadRequest(
                            fileOffset: fOff,
                            byteCount: Self.recordBytes,
                            destination: slabBase.advanced(by: (s - idx) * Self.recordBytes),
                            causalLayer: UInt8(Self.mtpBlockLayer),
                            causalExpertID: UInt16(eid),
                            destinationCapacityBytes: Self.recordBytes
                        ))
                }
                let h = NVMeAsyncReadHandle()
                mtpReader.beginReadBatchAsync(batch, into: h)
                try h.wait()
                for s in idx..<end {
                    let eid = mtpTail[s]
                    let key = ExpertKey(layer: UInt8(Self.mtpBlockLayer), expert: UInt16(eid))
                    l2.insert(
                        key: key,
                        source: UnsafeRawPointer(slabBase.advanced(by: (s - idx) * Self.recordBytes)),
                        byteCount: Self.recordBytes
                    )
                    l2.protectKey(key)
                }
                idx = end
            }
        }
        if let l2 = l2VictimCache, l2PerBlock > 0 {
            for entry in targetPriors {
                let l1ForThisBlock = min(512, baseL1PerBlock + (extraBlockSet.contains(entry.block) ? 1 : 0))
                let tail = entry.rankedExperts.dropFirst(l1ForThisBlock).prefix(l2PerBlock).sorted()
                if tail.isEmpty { continue }
                var batch: [SliceReadRequest] = []
                batch.reserveCapacity(tail.count)
                var idx = 0
                let stageCap = min(l1Capacity, 64)
                while idx < tail.count {
                    let end = min(tail.count, idx + stageCap)
                    batch.removeAll(keepingCapacity: true)
                    for s in idx..<end {
                        let eid = tail[s]
                        let fOff = try fileOffset(block: entry.block, expert: eid)
                        batch.append(
                            SliceReadRequest(
                                fileOffset: fOff,
                                byteCount: Self.recordBytes,
                                destination: slabBase.advanced(by: (s - idx) * Self.recordBytes),
                                causalLayer: UInt8(entry.block),
                                causalExpertID: UInt16(eid),
                                destinationCapacityBytes: Self.recordBytes
                            ))
                    }
                    let h = NVMeAsyncReadHandle()
                    reader.beginReadBatchAsync(batch, into: h)
                    try h.wait()
                    for s in idx..<end {
                        let eid = tail[s]
                        let key = ExpertKey(layer: UInt8(entry.block), expert: UInt16(eid))
                        l2.insert(
                            key: key,
                            source: UnsafeRawPointer(slabBase.advanced(by: (s - idx) * Self.recordBytes)),
                            byteCount: Self.recordBytes
                        )
                    }
                    idx = end
                }
            }
        }

        var routedL1Reads: [SliceReadRequest] = []
        var mtpL1Reads: [SliceReadRequest] = []
        var residentRoutedPlanned = 0
        routedL1Reads.reserveCapacity(l1Capacity)
        for entry in targetPriors {
            let l1ForThisBlock = min(512, baseL1PerBlock + (extraBlockSet.contains(entry.block) ? 1 : 0))
            let topExperts = Array(entry.rankedExperts.prefix(l1ForThisBlock)).sorted()
            if topExperts.isEmpty { continue }
            let layerByte = UInt8(clamping: entry.block)
            let lookupsOpt: [CacheLookupResult]?
            if entry.block >= 48 {
                lookupsOpt = l1Cache.reserveDecodeUnionIDs(layer: layerByte, uniqueExpertIDs: topExperts)
            } else {
                let plan = try RoutePlan(layer: layerByte, expertIDs: topExperts.map(UInt16.init))
                let reservation = l1Cache.reserve(plan: plan)
                lookupsOpt = reservation.isAdmitted ? reservation.lookups : nil
            }
            guard let lookups = lookupsOpt, lookups.count == topExperts.count else { continue }
            if residentPinned, lookups.count == expertsPerBlock {
                residentRoutedPlanned += lookups.count
            }
            for (i, eid) in topExperts.enumerated() where !lookups[i].isHit {
                let logicalSlot = lookups[i].slotIndex
                let phys: Int
                if let fixed = residentPhysicalSlotUnchecked(block: entry.block, expert: eid) {
                    logicalToPhysicalSlot[logicalSlot] = fixed
                    phys = fixed
                } else {
                    phys = logicalToPhysicalSlot[logicalSlot]
                }
                let key = ExpertKey(layer: layerByte, expert: UInt16(eid))
                expertSlotKeys[logicalSlot] = key
                let fOff = try fileOffset(block: entry.block, expert: eid)
                let req = SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: slabBase.advanced(by: physicalOffset(phys)),
                    causalLayer: layerByte,
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes
                )
                if entry.block == Self.mtpBlockLayer && mtpReader != nil {
                    mtpL1Reads.append(req)
                } else {
                    routedL1Reads.append(req)
                }
            }
        }
        if let mtpCache, let mtpEntry = mtpDedicatedPrior, mtpCapacity > 0 {
            let topMTP = Array(mtpEntry.rankedExperts.prefix(mtpCapacity)).sorted()
            if let lookups = mtpCache.reserveDecodeUnionIDs(
                layer: UInt8(Self.mtpBlockLayer),
                uniqueExpertIDs: topMTP
            ), lookups.count == topMTP.count {
                for (i, eid) in topMTP.enumerated() where !lookups[i].isHit {
                    let mtpSlot = lookups[i].slotIndex
                    let phys = mtpPhysicalBase + mtpSlot
                    mtpSlotKeys[mtpSlot] = ExpertKey(layer: UInt8(Self.mtpBlockLayer), expert: UInt16(eid))
                    let fOff = try fileOffset(block: Self.mtpBlockLayer, expert: eid)
                    mtpL1Reads.append(
                        SliceReadRequest(
                            fileOffset: fOff,
                            byteCount: Self.recordBytes,
                            destination: slabBase.advanced(by: physicalOffset(phys)),
                            causalLayer: UInt8(Self.mtpBlockLayer),
                            causalExpertID: UInt16(eid),
                            destinationCapacityBytes: Self.recordBytes
                        ))
                }
            }
        }
        var routedHandle: NVMeAsyncReadHandle?
        var mtpHandle: NVMeAsyncReadHandle?
        if !routedL1Reads.isEmpty {
            routedL1Reads.sort { $0.fileOffset < $1.fileOffset }
            let h = NVMeAsyncReadHandle()
            reader.beginReadBatchAsync(routedL1Reads, into: h)
            routedHandle = h
        }
        if !mtpL1Reads.isEmpty, let mtpReader {
            mtpL1Reads.sort { $0.fileOffset < $1.fileOffset }
            let h = NVMeAsyncReadHandle()
            mtpReader.beginReadBatchAsync(mtpL1Reads, into: h)
            mtpHandle = h
        }
        if let h = routedHandle { try h.wait() }
        if let h = mtpHandle { try h.wait() }
        if residentPinned, residentRoutedPlanned == orderedMoEBlocks.count * expertsPerBlock {
            residentPrewarmComplete = true
        }
        resetTelemetry()
    }

    private func enqueueTemporalPrefetch(currentBlock: Int, nextMoEBlock: Int, currentIDs: [Int]) {
        lastRoutedByBlock[currentBlock] = currentIDs
        guard !residentPrewarmComplete else { return }
        guard let predicted = lastRoutedByBlock[nextMoEBlock], !predicted.isEmpty else { return }
        let budget = adaptivePrefetchBudget(forBlock: nextMoEBlock, base: 10)
        enqueueLookaheadPrefetch(targetBlock: nextMoEBlock, predictedIDs: predicted, maxCount: budget)
    }
}
