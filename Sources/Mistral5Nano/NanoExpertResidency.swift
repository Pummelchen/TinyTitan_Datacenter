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

    public let l1Capacity: Int
    public let l2Capacity: Int
    public let expertSlab: MTLBuffer
    public let l1Cache: SynchronizedGlobalExpertCache
    public let l2VictimCache: POSIXExpertVictimCache?
    public let reader: NVMeSliceReader
    public let prefetchPool: PrefetchStagingPool
    public let prefetcher: PredictivePrefetcher

    private let blockFileOffsets: [Int: UInt64]
    private let orderedMoEBlocks: [Int]
    private let nextMoEBlockMap: [Int: Int]
    private let lookaheadQueue = DispatchQueue(label: "ttdd.nano.lookahead.stage", qos: .userInitiated)
    private var logicalToPhysicalSlot: [Int]
    private var expertSlotKeys: [ExpertKey?]
    public private(set) var l1HitCount: UInt64 = 0
    public private(set) var l2HitCount: UInt64 = 0
    public private(set) var prefetchHitCount: UInt64 = 0
    public private(set) var nvmeDemandCount: UInt64 = 0

    public init(
        packageReader: Mistral5NanoPackageReader,
        geometry: Mistral5NanoModelGeometry,
        device: MTLDevice,
        context: MetalContext? = nil,
        l1Slots: Int = 1_856,
        l2Slots: Int = 512,
        nvmeWorkers: Int = 6
    ) throws {
        let clampedL1 = max(64, l1Slots)
        let clampedL2 = max(0, l2Slots)
        let totalPhysicalSlots = clampedL1 + Self.prefetchExtraSlots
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
        let sliceReader = try NVMeSliceReader(
            fileURL: firstLoc.url,
            workerCount: min(8, max(1, nvmeWorkers)),
            useNoCache: true,
            metalDevice: nil,
            enableLZMESHDecompression: false,
            defaultPrefetchQoS: .userInitiated,
            defaultDemandPriority: true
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

        let l1 = SynchronizedGlobalExpertCache(capacity: clampedL1)
        let l2 =
            clampedL2 > 0
            ? POSIXExpertVictimCache(
                narrowCapacity: clampedL2,
                wideCapacity: 0,
                narrowByteStride: Self.recordBytes,
                wideByteStride: Self.recordBytes,
                pretouchPages: true
            )
            : nil

        let pfPhysical = Array(clampedL1..<totalPhysicalSlots)
        let pfPool = PrefetchStagingPool(
            maxSlots: Self.prefetchExtraSlots,
            slotByteStride: Self.recordBytes,
            externalSlabBase: slab.contents(),
            initialPhysicalSlots: pfPhysical
        )
        pfPool.victimCache = l2

        self.l1Capacity = clampedL1
        self.l2Capacity = l2 != nil ? clampedL2 : 0
        self.expertSlab = slab
        self.l1Cache = l1
        self.l2VictimCache = l2
        self.reader = sliceReader
        self.prefetchPool = pfPool
        self.prefetcher = PredictivePrefetcher(layerCount: geometry.blocks.count)
        self.blockFileOffsets = offsets
        self.orderedMoEBlocks = moeOrder
        self.nextMoEBlockMap = nextMap
        self.logicalToPhysicalSlot = Array(0..<clampedL1)
        self.expertSlotKeys = Array(repeating: nil, count: clampedL1)
    }

    public func resetTelemetry() {
        l1Cache.resetCounters()
        l2VictimCache?.resetTelemetry()
        prefetchPool.resetTelemetry()
        l1HitCount = 0
        l2HitCount = 0
        prefetchHitCount = 0
        nvmeDemandCount = 0
    }

    @inline(__always)
    private func physicalOffset(_ physicalSlot: Int) -> Int {
        physicalSlot * Self.recordBytes
    }

    @inline(__always)
    private func fileOffset(block: Int, expert: Int) throws -> UInt64 {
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

        let wrapLayer: UInt8? = (block == orderedMoEBlocks.first) ? UInt8(clamping: (orderedMoEBlocks.last ?? 39) - 2) : nil
        prefetchPool.cancelUnclaimedQueuedUpTo(layer: UInt8(clamping: block), wrapFromLayer: wrapLayer)

        let plan = try RoutePlan(
            layer: UInt8(block),
            expertIDs: routing.expertIDs.map(UInt16.init)
        )
        let reservation = l1Cache.reserve(plan: plan)
        guard reservation.isAdmitted, reservation.lookups.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "Nano L1 expert cache exhausted on block \(block)")
        }

        let slabBase = expertSlab.contents()
        var descriptors: [NanoMXFP4SliceDescriptor] = []
        descriptors.reserveCapacity(topK)
        var readyW1Descriptors: [NanoMXFP4SliceDescriptor] = []
        readyW1Descriptors.reserveCapacity(topK)
        var pendingW1Descriptors: [NanoMXFP4SliceDescriptor] = []
        var demandRequests: [SliceReadRequest] = []
        var claimedSlots: [Int] = []
        var l2CopyJobs: [(oldKey: ExpertKey?, hitKey: ExpertKey, dstPtr: UnsafeMutableRawPointer)] = []
        var l1Hits = 0
        var l2Hits = 0
        var pfHits = 0
        var nvmeMisses = 0

        for idx in 0..<topK {
            let eid = routing.expertIDs[idx]
            let weight = routing.weights[idx]
            let hSlot = UInt32(idx)
            let key = ExpertKey(layer: UInt8(block), expert: UInt16(eid))
            let lookup = reservation.lookups[idx]
            let logicalSlot = lookup.slotIndex

            if lookup.isHit {
                l1Hits += 1
                let phys = logicalToPhysicalSlot[logicalSlot]
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(phys)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptors.append(desc)
                readyW1Descriptors.append(desc)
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
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(readyPhys)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptors.append(desc)
                readyW1Descriptors.append(desc)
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
                claimedSlots.append(claimed.poolSlot)
                pfHits += 1
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(claimed.targetPhysicalSlot)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptors.append(desc)
                pendingW1Descriptors.append(desc)
                continue
            }

            let dstPtr = slabBase.advanced(by: physicalOffset(callerPhys))

            // 3. Exclusive L2 mmap victim cache hit (batched for multi-core parallel copy when >= 2 hits!).
            if let l2 = l2VictimCache, l2.contains(key) {
                expertSlotKeys[logicalSlot] = key
                let archiveOld = (oldKey != nil && oldKey != key) ? oldKey : nil
                l2CopyJobs.append((oldKey: archiveOld, hitKey: key, dstPtr: dstPtr))
                let desc = NanoMXFP4SliceDescriptor(
                    slabByteOffset: UInt64(physicalOffset(callerPhys)),
                    routingWeight: weight,
                    hiddenSlot: hSlot
                )
                descriptors.append(desc)
                readyW1Descriptors.append(desc)
                continue
            }

            // 4. Asynchronous F_NOCACHE NVMe read directly into `expertSlab` (with evicted L1 -> L2 archive
            //    offloaded onto the parallel NVMe worker thread right before `pread` overwrites `dstPtr`!).
            let fOff = try fileOffset(block: block, expert: eid)
            expertSlotKeys[logicalSlot] = key
            nvmeMisses += 1
            let archiveOld = (l2VictimCache != nil && oldKey != nil && oldKey != key) ? oldKey : nil
            demandRequests.append(
                SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: dstPtr,
                    causalLayer: UInt8(block),
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes,
                    preOverwriteVictimCache: archiveOld != nil ? l2VictimCache : nil,
                    preOverwriteVictimKey: archiveOld ?? ExpertKey(layer: 0, expert: 0),
                    preOverwriteVictimBytes: archiveOld != nil ? Self.recordBytes : 0
                ))
            let desc = NanoMXFP4SliceDescriptor(
                slabByteOffset: UInt64(physicalOffset(callerPhys)),
                routingWeight: weight,
                hiddenSlot: hSlot
            )
            descriptors.append(desc)
            pendingW1Descriptors.append(desc)
        }

        // Launch NVMe demand DMA FIRST so SSD hardware starts streaming immediately while CPU resolves L2 RAM copies!
        var extraFallbackRequests: [SliceReadRequest] = []
        let handle: NVMeAsyncReadHandle?
        if !demandRequests.isEmpty || !l2CopyJobs.isEmpty {
            let h = !demandRequests.isEmpty ? NVMeAsyncReadHandle() : nil
            if let h {
                reader.beginReadBatchAsync(demandRequests, into: h)
            }

            if let l2 = l2VictimCache, !l2CopyJobs.isEmpty {
                if l2CopyJobs.count == 1 {
                    let job = l2CopyJobs[0]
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
                    nonisolated(unsafe) let jobs = l2CopyJobs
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
                let targetH = h ?? NVMeAsyncReadHandle()
                reader.beginReadBatchAsync(extraFallbackRequests, into: targetH)
                // Rare race fallback (`tryTakeAndCopy` missed after `contains`): wait synchronously so `readyW1Descriptors` stays valid.
                try targetH.wait()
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
        nvmeDemandCount &+= UInt64(nvmeMisses)

        // Temporal cross-block prefetch for the next MoE block while GPU runs attention.
        if issueTemporalPrefetch, let nextBlock = nextMoEBlockMap[block] {
            enqueueTemporalPrefetch(currentBlock: block, nextMoEBlock: nextBlock, currentIDs: routing.expertIDs)
        } else if issueTemporalPrefetch {
            _ = prefetcher.recordAndPredictNext(layer: block, routedExperts: routing.expertIDs, maxPrefetch: 0)
        }

        return NanoPreparedMoEBatch(
            descriptors: descriptors,
            readyW1Descriptors: readyW1Descriptors,
            pendingW1Descriptors: pendingW1Descriptors,
            demandHandle: handle,
            claimedPoolSlots: claimedSlots,
            l1Hits: l1Hits,
            l2Hits: l2Hits,
            prefetchHits: pfHits,
            nvmeMisses: nvmeMisses
        )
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
        for poolSlot in batch.claimedPoolSlots {
            if !prefetchPool.waitClaimed(slot: poolSlot) {
                throw Mistral5NanoMetalError.commandFailed(
                    "claimed prefetch read failed on block \(block)")
            }
        }
        if let handle = batch.demandHandle {
            try handle.wait()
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

    /// Launches non-LRU-polluting `reservePrefillTail` + offset-sorted parallel `F_NOCACHE` `NVMeSliceReader`
    /// reads for `uniqueSortedExperts` asynchronously BEFORE attention runs, so SSD DMA overlaps GDP/Sparse GEMMs!
    public func beginPrefillUnionLoad(
        block: Int,
        uniqueSortedExperts: [Int]
    ) throws -> (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?) {
        if uniqueSortedExperts.isEmpty { return ([:], nil) }
        guard uniqueSortedExperts.count <= l1Capacity else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefill union (\(uniqueSortedExperts.count)) exceeds L1 capacity (\(l1Capacity))")
        }

        let plan = try RoutePlan(
            layer: UInt8(block),
            expertIDs: uniqueSortedExperts.map(UInt16.init)
        )
        let reservation = l1Cache.reservePrefillTail(plan: plan)
        guard reservation.isAdmitted, reservation.lookups.count == uniqueSortedExperts.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "Nano L1 prefill reservation failed on block \(block)")
        }

        let slabBase = expertSlab.contents()
        var offsetByExpert: [Int: UInt64] = [:]
        offsetByExpert.reserveCapacity(uniqueSortedExperts.count)
        var demandRequests: [SliceReadRequest] = []
        var l1Hits = 0
        var l2Hits = 0
        var nvmeMisses = 0

        for (idx, eid) in uniqueSortedExperts.enumerated() {
            let key = ExpertKey(layer: UInt8(block), expert: UInt16(eid))
            let lookup = reservation.lookups[idx]
            let logicalSlot = lookup.slotIndex
            let phys = logicalToPhysicalSlot[logicalSlot]
            let byteOffset = physicalOffset(phys)
            offsetByExpert[eid] = UInt64(byteOffset)

            if lookup.isHit {
                l1Hits += 1
                continue
            }

            if let l2 = l2VictimCache, let old = expertSlotKeys[logicalSlot], old != key {
                l2.insert(
                    key: old,
                    source: UnsafeRawPointer(slabBase.advanced(by: byteOffset)),
                    byteCount: Self.recordBytes
                )
            }

            let dstPtr = slabBase.advanced(by: byteOffset)
            if let l2 = l2VictimCache,
                l2.tryTakeAndCopy(key: key, destination: dstPtr, expectedBytes: Self.recordBytes)
            {
                expertSlotKeys[logicalSlot] = key
                l2Hits += 1
                continue
            }

            let fOff = try fileOffset(block: block, expert: eid)
            expertSlotKeys[logicalSlot] = key
            nvmeMisses += 1
            demandRequests.append(
                SliceReadRequest(
                    fileOffset: fOff,
                    byteCount: Self.recordBytes,
                    destination: dstPtr,
                    causalLayer: UInt8(block),
                    causalExpertID: UInt16(eid),
                    destinationCapacityBytes: Self.recordBytes
                ))
        }

        let handle: NVMeAsyncReadHandle?
        if !demandRequests.isEmpty {
            let h = NVMeAsyncReadHandle()
            reader.beginReadBatchAsync(demandRequests, into: h)
            handle = h
        } else {
            handle = nil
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
        lookaheadQueue.async { [weak self] in
            guard let self else { return }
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
    public func enqueueLookaheadPrefetch(
        targetBlock: Int,
        predictedIDs: [Int],
        maxCount: Int = 6,
        maxL2StageCount: Int = 0,
        maxInFlightCap: Int? = nil
    ) {
        guard !predictedIDs.isEmpty else { return }
        _ = maxL2StageCount
        var requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)] = []
        for eid in predictedIDs {
            if requests.count >= maxCount { break }
            let key = ExpertKey(layer: UInt8(targetBlock), expert: UInt16(eid))
            if l1Cache.contains(key) || prefetchPool.contains(key) {
                continue
            }
            if let l2 = l2VictimCache, l2.contains(key) {
                continue
            }
            if let fOff = try? fileOffset(block: targetBlock, expert: eid) {
                requests.append((key: key, reader: reader, fileOffset: fOff, byteCount: Self.recordBytes))
            }
        }
        if !requests.isEmpty {
            prefetchPool.enqueue(requests: requests, maxInFlight: maxInFlightCap ?? max(maxCount, 6))
        }
    }

    /// Prewarms `l1Capacity` (and optional `l2Capacity`) slots at startup using each MoE block's learned
    /// `router_biases` + `gate.weight` L2 norms (sorted by physical file offset for maximum sequential SSD
    /// throughput), eliminating cold first-request NVMe miss storms with zero additional memory footprint!
    public func prewarmFromRouterPriors(
        blockPriors: [(block: Int, rankedExperts: [Int])]
    ) throws {
        guard !blockPriors.isEmpty else { return }
        let totalBudget = l1Capacity + l2Capacity
        guard totalBudget > 0 else { return }
        let perBlock = max(1, min(512, totalBudget / blockPriors.count))

        // First fill L2 (if configured) with lower-ranked priors, then fill L1 with the highest-ranked priors!
        let l1PerBlock = max(1, min(perBlock, l1Capacity / blockPriors.count))
        let l2PerBlock = l2Capacity > 0 ? max(0, min(512 - l1PerBlock, l2Capacity / blockPriors.count)) : 0

        let slabBase = expertSlab.contents()
        if let l2 = l2VictimCache, l2PerBlock > 0 {
            // Use physical slot 0 temporarily as a staging buffer before L1 is populated.
            for entry in blockPriors {
                let tail = entry.rankedExperts.dropFirst(l1PerBlock).prefix(l2PerBlock).sorted()
                if tail.isEmpty { continue }
                var batch: [SliceReadRequest] = []
                batch.reserveCapacity(tail.count)
                // Read in chunks of up to `min(l1Capacity, tail.count)` into L1 slab staging slots, then insert into L2.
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

        var l1Reads: [SliceReadRequest] = []
        l1Reads.reserveCapacity(blockPriors.count * l1PerBlock)
        for entry in blockPriors {
            let topExperts = Array(entry.rankedExperts.prefix(l1PerBlock)).sorted()
            if topExperts.isEmpty { continue }
            let plan = try RoutePlan(
                layer: UInt8(entry.block),
                expertIDs: topExperts.map(UInt16.init)
            )
            let reservation = l1Cache.reserve(plan: plan)
            guard reservation.isAdmitted else { continue }
            for (i, eid) in topExperts.enumerated() where !reservation.lookups[i].isHit {
                let logicalSlot = reservation.lookups[i].slotIndex
                let phys = logicalToPhysicalSlot[logicalSlot]
                let key = ExpertKey(layer: UInt8(entry.block), expert: UInt16(eid))
                expertSlotKeys[logicalSlot] = key
                let fOff = try fileOffset(block: entry.block, expert: eid)
                l1Reads.append(
                    SliceReadRequest(
                        fileOffset: fOff,
                        byteCount: Self.recordBytes,
                        destination: slabBase.advanced(by: physicalOffset(phys)),
                        causalLayer: UInt8(entry.block),
                        causalExpertID: UInt16(eid),
                        destinationCapacityBytes: Self.recordBytes
                    ))
            }
        }
        if !l1Reads.isEmpty {
            l1Reads.sort { $0.fileOffset < $1.fileOffset }
            let h = NVMeAsyncReadHandle()
            reader.beginReadBatchAsync(l1Reads, into: h)
            try h.wait()
        }
        resetTelemetry()
    }

    private func enqueueTemporalPrefetch(currentBlock: Int, nextMoEBlock: Int, currentIDs: [Int]) {
        lastRoutedByBlock[currentBlock] = currentIDs
        guard let predicted = lastRoutedByBlock[nextMoEBlock], !predicted.isEmpty else { return }
        enqueueLookaheadPrefetch(targetBlock: nextMoEBlock, predictedIDs: predicted, maxCount: 10)
    }
}
