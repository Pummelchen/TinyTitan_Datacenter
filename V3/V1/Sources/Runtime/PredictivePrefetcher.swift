import Core
import Foundation
import Package

/// Phase B1 predictive slice prefetcher: tracks recent top-K routing transitions
/// and issues asynchronous NVMe prefetch requests for layer `l + 1` while layer `l` computes.
public final class PredictivePrefetcher: @unchecked Sendable {
    private let lock = NSLock()
    private var lastRoutedByLayer: [[Int]]
    private let layerCount: Int
    public private(set) var prefetchesIssued: Int = 0
    public private(set) var prefetchHits: Int = 0

    public init(layerCount: Int = 48) {
        self.layerCount = layerCount
        self.lastRoutedByLayer = Array(repeating: [], count: layerCount)
    }

    /// Records the actual experts routed at `layer` and returns the predicted expert IDs
    /// for `layer + 1` based on the previous token's routing at `layer + 1` (temporal locality).
    public func recordAndPredictNext(layer: Int, routedExperts: [Int], maxPrefetch: Int = 6) -> [ExpertKey] {
        lock.lock()
        defer { lock.unlock() }
        if layer >= 0 && layer < layerCount {
            let prev = Set(lastRoutedByLayer[layer])
            for e in routedExperts where prev.contains(e) {
                prefetchHits += 1
            }
            lastRoutedByLayer[layer] = routedExperts
        }
        let nextLayer = layer + 1
        guard nextLayer < layerCount else { return [] }
        let candidates = Array(lastRoutedByLayer[nextLayer].prefix(maxPrefetch))
        prefetchesIssued += candidates.count
        return candidates.map { ExpertKey(layer: UInt8(nextLayer), expert: UInt16($0)) }
    }
}

public struct PrefetchEnqueueItem: @unchecked Sendable {
    public let key: ExpertKey
    public let reader: NVMeSliceReader
    public let fileOffset: UInt64
    public let logicalSlotBytes: Int
    public let physReadBytes: Int
    public let lzmeshCompressedBytes: Int
    public let lzmeshRawOutputBytes: Int

    public init(
        key: ExpertKey,
        reader: NVMeSliceReader,
        fileOffset: UInt64,
        logicalSlotBytes: Int,
        physReadBytes: Int = 0,
        lzmeshCompressedBytes: Int = 0,
        lzmeshRawOutputBytes: Int = 0
    ) {
        self.key = key
        self.reader = reader
        self.fileOffset = fileOffset
        self.logicalSlotBytes = logicalSlotBytes
        self.physReadBytes = physReadBytes > 0 ? physReadBytes : logicalSlotBytes
        self.lzmeshCompressedBytes = lzmeshCompressedBytes
        self.lzmeshRawOutputBytes = lzmeshRawOutputBytes
    }
}

/// Persistent per-slice ring staging pool for multi-layer asynchronous F_NOCACHE NVMe prefetching.
/// Each slot tracks its own `NVMeAsyncReadHandle` so completed prefetches can be consumed immediately
/// without waiting for later-layer (`L+2`) prefetches, and ready slots persist across layers until consumed
/// or evicted FIFO.
public final class PrefetchStagingPool: @unchecked Sendable {
    private let maxSlots: Int
    private let isDualStride: Bool
    private let narrowSlots: Int
    private let wideSlots: Int
    private let narrowByteStride: Int
    private let wideByteStride: Int
    private let narrowPhysicalSlotCount: Int
    private let wideRegionByteOffset: Int
    private let externalSlabBase: UnsafeMutableRawPointer?
    private let storage: UnsafeMutableRawPointer
    private let lock = NSLock()
    private var slotPhysicalIndices: [Int]
    private var slotKeys: [ExpertKey?]
    private var slotBytes: [Int]
    private var slotHandles: [NVMeAsyncReadHandle?]
    private var claimedHandles: [NVMeAsyncReadHandle?]
    private var slotClaimed: [Bool]
    private var slotCopying: [Bool]
    private var slotEvictedL1: [(key: ExpertKey, byteCount: Int)?]
    public weak var victimCache: POSIXExpertVictimCache?
    private var keyToSlot: [ExpertKey: Int] = [:]
    private var narrowRingCursor: Int = 0
    private var wideRingCursor: Int = 0
    private static let cancelStaleEnabled =
        ProcessInfo.processInfo.environment["TTDD_CANCEL_STALE_PF"] != "0"
    private var closed: Bool = false
    public private(set) var scheduledCount = 0
    public private(set) var servedCount = 0
    public private(set) var cancelledCount = 0

    public init(
        maxSlots: Int = 14,
        slotByteStride: Int,
        externalSlabBase: UnsafeMutableRawPointer? = nil,
        initialPhysicalSlots: [Int] = []
    ) {
        self.maxSlots = maxSlots
        self.isDualStride = false
        self.narrowSlots = maxSlots
        self.wideSlots = 0
        self.narrowByteStride = slotByteStride
        self.wideByteStride = slotByteStride
        self.narrowPhysicalSlotCount = Int.max
        self.wideRegionByteOffset = 0
        if let extBase = externalSlabBase, initialPhysicalSlots.count == maxSlots {
            self.externalSlabBase = extBase
            self.storage = extBase
            self.slotPhysicalIndices = initialPhysicalSlots
        } else {
            self.externalSlabBase = nil
            self.storage = UnsafeMutableRawPointer.allocate(byteCount: maxSlots * slotByteStride, alignment: 16_384)
            self.slotPhysicalIndices = Array(0..<maxSlots)
        }
        self.slotKeys = Array(repeating: nil, count: maxSlots)
        self.slotBytes = Array(repeating: 0, count: maxSlots)
        self.slotHandles = Array(repeating: nil, count: maxSlots)
        self.claimedHandles = Array(repeating: nil, count: maxSlots)
        self.slotClaimed = Array(repeating: false, count: maxSlots)
        self.slotCopying = Array(repeating: false, count: maxSlots)
        self.slotEvictedL1 = Array(repeating: nil, count: maxSlots)
    }

    /// Initializes a dual-stride (`544 KiB` narrow + `816 KiB` wide) staging/zero-copy prefetch pool.
    /// Pool slots `0..<narrowSlots` map strictly to narrow physical slots (`< narrowPhysicalSlotCount`),
    /// and pool slots `narrowSlots..<(narrowSlots + wideSlots)` map strictly to wide physical slots
    /// (`>= narrowPhysicalSlotCount`), guaranteeing zero cross-stride physical swaps.
    public init(
        narrowSlots: Int = 10,
        wideSlots: Int = 10,
        narrowByteStride: Int,
        wideByteStride: Int,
        externalSlabBase: UnsafeMutableRawPointer? = nil,
        narrowPhysicalSlotCount: Int = 0,
        wideRegionByteOffset: Int = 0,
        initialNarrowPhysicalSlots: [Int] = [],
        initialWidePhysicalSlots: [Int] = []
    ) {
        precondition(narrowSlots > 0 && wideSlots > 0, "Dual-stride prefetch slot counts must be positive")
        let total = narrowSlots + wideSlots
        self.maxSlots = total
        self.isDualStride = true
        self.narrowSlots = narrowSlots
        self.wideSlots = wideSlots
        self.narrowByteStride = narrowByteStride
        self.wideByteStride = wideByteStride
        if let extBase = externalSlabBase,
            initialNarrowPhysicalSlots.count == narrowSlots,
            initialWidePhysicalSlots.count == wideSlots
        {
            self.externalSlabBase = extBase
            self.storage = extBase
            self.narrowPhysicalSlotCount = narrowPhysicalSlotCount
            self.wideRegionByteOffset = wideRegionByteOffset
            self.slotPhysicalIndices = initialNarrowPhysicalSlots + initialWidePhysicalSlots
        } else {
            self.externalSlabBase = nil
            let totalBytes = narrowSlots * narrowByteStride + wideSlots * wideByteStride
            self.storage = UnsafeMutableRawPointer.allocate(byteCount: totalBytes, alignment: 16_384)
            self.narrowPhysicalSlotCount = narrowSlots
            self.wideRegionByteOffset = narrowSlots * narrowByteStride
            self.slotPhysicalIndices = Array(0..<total)
        }
        self.slotKeys = Array(repeating: nil, count: total)
        self.slotBytes = Array(repeating: 0, count: total)
        self.slotHandles = Array(repeating: nil, count: total)
        self.claimedHandles = Array(repeating: nil, count: total)
        self.slotClaimed = Array(repeating: false, count: total)
        self.slotCopying = Array(repeating: false, count: total)
        self.slotEvictedL1 = Array(repeating: nil, count: total)
    }

    deinit {
        for h in slotHandles { try? h?.wait() }
        for h in claimedHandles { try? h?.wait() }
        if externalSlabBase == nil { storage.deallocate() }
    }

    @inline(__always)
    private func slotPointer(_ slot: Int) -> UnsafeMutableRawPointer {
        if let extBase = externalSlabBase {
            let phys = slotPhysicalIndices[slot]
            if phys < narrowPhysicalSlotCount {
                return extBase.advanced(by: phys * narrowByteStride)
            } else {
                return extBase.advanced(by: wideRegionByteOffset + (phys - narrowPhysicalSlotCount) * wideByteStride)
            }
        }
        if slot < narrowSlots {
            return storage.advanced(by: slot * narrowByteStride)
        } else {
            return storage.advanced(by: narrowSlots * narrowByteStride + (slot - narrowSlots) * wideByteStride)
        }
    }

    @inline(__always)
    private func isPhysicalSlotCompatible(poolSlot: Int, callerPhysicalSlot: Int) -> Bool {
        guard isDualStride else { return callerPhysicalSlot >= 0 }
        if poolSlot < narrowSlots {
            return callerPhysicalSlot >= 0 && callerPhysicalSlot < narrowPhysicalSlotCount
        } else {
            return callerPhysicalSlot >= narrowPhysicalSlotCount
        }
    }

    public func resetTelemetry() {
        lock.lock()
        scheduledCount = 0
        servedCount = 0
        cancelledCount = 0
        lock.unlock()
    }

    /// Atomically cancels any unclaimed, not-yet-started speculative `pread` for `layer` once `layer`'s
    /// actual top-10 routing decision has already claimed all required slices (PDScope §3.2 overfetch elimination).
    public func cancelUnclaimedQueued(forLayer layer: UInt8) {
        guard Self.cancelStaleEnabled else { return }
        lock.lock()
        defer { lock.unlock() }
        for i in 0..<maxSlots {
            guard let key = slotKeys[i],
                key.layer == layer,
                !slotClaimed[i],
                claimedHandles[i] == nil,
                !slotCopying[i],
                let h = slotHandles[i]
            else { continue }
            if h.tryCancelBeforeStart() {
                let cancelledBytes = slotBytes[i]
                keyToSlot.removeValue(forKey: key)
                slotKeys[i] = nil
                slotBytes[i] = 0
                slotHandles[i] = nil
                cancelledCount += 1
                let cp = CausalProfiler.shared
                if cp.enabled {
                    let wideFlag: UInt8 = cancelledBytes > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
                    cp.record(
                        op: .nvmeCancelled,
                        flags: CausalEventFlags.instant | CausalEventFlags.nvmeSpeculative | wideFlag,
                        layer: key.layer,
                        auxID: UInt32(key.expert),
                        cbID: UInt32(cancelledBytes)
                    )
                }
            }
        }
    }

    /// Cancels any unclaimed, not-yet-started speculative `pread` whose target layer is `<= maxLayer`
    /// (plus wraparound layers from the previous token when `maxLayer == firstMoELayer`), freeing NVMe worker
    /// lanes immediately before issuing demand reads!
    public func cancelUnclaimedQueuedUpTo(layer maxLayer: UInt8, wrapFromLayer: UInt8? = nil) {
        guard Self.cancelStaleEnabled else { return }
        lock.lock()
        defer { lock.unlock() }
        for i in 0..<maxSlots {
            guard let key = slotKeys[i],
                !slotClaimed[i],
                claimedHandles[i] == nil,
                !slotCopying[i],
                let h = slotHandles[i]
            else { continue }
            let isStale = (key.layer <= maxLayer) || (wrapFromLayer != nil && key.layer >= (wrapFromLayer ?? 255))
            guard isStale else { continue }
            if h.tryCancelBeforeStart() {
                keyToSlot.removeValue(forKey: key)
                slotKeys[i] = nil
                slotBytes[i] = 0
                slotHandles[i] = nil
                cancelledCount += 1
            }
        }
    }

    public func closeAndDrain() {
        lock.lock()
        closed = true
        let handles = slotHandles + claimedHandles
        for i in 0..<maxSlots {
            slotKeys[i] = nil
            slotBytes[i] = 0
            slotHandles[i] = nil
            claimedHandles[i] = nil
            slotClaimed[i] = false
            slotEvictedL1[i] = nil
        }
        keyToSlot.removeAll(keepingCapacity: true)
        lock.unlock()
        for h in handles { try? h?.wait() }
    }

    public func clearAll() {
        lock.lock()
        let handles = slotHandles + claimedHandles
        for i in 0..<maxSlots {
            slotKeys[i] = nil
            slotBytes[i] = 0
            slotHandles[i] = nil
            claimedHandles[i] = nil
            slotClaimed[i] = false
            slotEvictedL1[i] = nil
        }
        keyToSlot.removeAll(keepingCapacity: true)
        lock.unlock()
        for h in handles { try? h?.wait() }
    }

    public func resetPhysicalSlots(_ slots: [Int]) {
        clearAll()
        guard slots.count == maxSlots else { return }
        lock.lock()
        slotPhysicalIndices = slots
        lock.unlock()
    }

    public func resetDualPhysicalSlots(narrow: [Int], wide: [Int]) {
        clearAll()
        guard isDualStride, narrow.count == narrowSlots, wide.count == wideSlots else { return }
        lock.lock()
        slotPhysicalIndices = narrow + wide
        lock.unlock()
    }

    public func contains(_ key: ExpertKey) -> Bool {
        lock.lock()
        let present = keyToSlot[key] != nil
        lock.unlock()
        return present
    }

    public func containsAll(_ items: [(key: ExpertKey, expectedBytes: Int)]) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        for item in items {
            guard let s = keyToSlot[item.key], slotBytes[s] == item.expectedBytes else {
                return false
            }
        }
        return true
    }

    public var inFlightCount: Int {
        lock.lock()
        defer { lock.unlock() }
        var n = 0
        for i in 0..<maxSlots {
            if let h = slotHandles[i], !h.isCompleted { n += 1 }
            if let ch = claimedHandles[i], !ch.isCompleted { n += 1 }
        }
        return n
    }

    /// Enqueues non-duplicate slice reads in exact router-probability priority order (never sorting by
    /// `fileOffset` before `maxInFlight` truncation or worker launch, so top-1/top-2 misses always start DMA first!).
    @discardableResult
    public func enqueue(
        requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)],
        maxInFlight: Int = 6
    ) -> Int {
        guard !requests.isEmpty else { return 0 }
        return enqueueItems(
            requests.map {
                PrefetchEnqueueItem(
                    key: $0.key,
                    reader: $0.reader,
                    fileOffset: $0.fileOffset,
                    logicalSlotBytes: $0.byteCount
                )
            },
            maxInFlight: maxInFlight
        )
    }

    @discardableResult
    public func enqueueItems(
        _ requests: [PrefetchEnqueueItem],
        maxInFlight: Int = 6
    ) -> Int {
        guard !requests.isEmpty else { return 0 }
        var toLaunch:
            [(
                poolSlot: Int,
                evicted: (key: ExpertKey, byteCount: Int)?,
                evictedPool: (key: ExpertKey, byteCount: Int)?,
                reader: NVMeSliceReader,
                req: SliceReadRequest,
                handle: NVMeAsyncReadHandle
            )] = []
        toLaunch.reserveCapacity(requests.count)

        lock.lock()
        if closed {
            lock.unlock()
            return 0
        }
        var currentInFlight = 0
        for i in 0..<maxSlots {
            if let h = slotHandles[i], !h.isCompleted { currentInFlight += 1 }
            if let ch = claimedHandles[i], !ch.isCompleted { currentInFlight += 1 }
        }
        for item in requests {
            if currentInFlight >= maxInFlight { break }
            let byteCount = item.logicalSlotBytes
            guard byteCount > 0, keyToSlot[item.key] == nil else { continue }
            let useWideRing: Bool
            if isDualStride {
                if byteCount <= narrowByteStride {
                    useWideRing = false
                } else if byteCount <= wideByteStride {
                    useWideRing = true
                } else {
                    continue
                }
            } else {
                guard byteCount <= narrowByteStride else { continue }
                useWideRing = false
            }
            let ringStart = useWideRing ? narrowSlots : 0
            let ringCount = useWideRing ? wideSlots : narrowSlots
            let cursor = useWideRing ? wideRingCursor : narrowRingCursor
            var chosen: Int? = nil
            // 1) Prefer an empty, unclaimed slot within the matching stride sub-ring
            for probe in 0..<ringCount {
                let idx = ringStart + ((cursor + probe) % ringCount)
                if slotKeys[idx] == nil && !slotClaimed[idx] && claimedHandles[idx] == nil && !slotCopying[idx] {
                    chosen = idx
                    break
                }
            }
            // 2) Otherwise evict the oldest completed & unclaimed slot within the matching stride sub-ring
            var evictedPoolSlice: (key: ExpertKey, byteCount: Int)? = nil
            if chosen == nil {
                for probe in 0..<ringCount {
                    let idx = ringStart + ((cursor + probe) % ringCount)
                    if !slotClaimed[idx], claimedHandles[idx] == nil, !slotCopying[idx], slotHandles[idx]?.isCompleted ?? true {
                        if let oldKey = slotKeys[idx] {
                            let oldBytes = slotBytes[idx]
                            let oldHadError = slotHandles[idx]?.hasError ?? false
                            keyToSlot.removeValue(forKey: oldKey)
                            if !oldHadError && oldBytes > 0 && victimCache != nil {
                                evictedPoolSlice = (key: oldKey, byteCount: oldBytes)
                            }
                            let cp = CausalProfiler.shared
                            if cp.enabled {
                                let wideFlag: UInt8 = oldBytes > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
                                cp.record(
                                    op: .nvmePrefetchEvictedUnused,
                                    flags: CausalEventFlags.instant | CausalEventFlags.nvmeSpeculative | wideFlag,
                                    layer: oldKey.layer,
                                    auxID: UInt32(oldKey.expert),
                                    cbID: UInt32(oldBytes)
                                )
                            }
                        }
                        slotKeys[idx] = nil
                        slotHandles[idx] = nil
                        chosen = idx
                        break
                    }
                }
            }
            guard let slot = chosen else { continue }
            if useWideRing {
                wideRingCursor = ((slot - ringStart) + 1) % ringCount
            } else {
                narrowRingCursor = ((slot - ringStart) + 1) % ringCount
            }
            let pendingEvicted = slotEvictedL1[slot]
            slotEvictedL1[slot] = nil
            let handle = NVMeAsyncReadHandle()
            handle.enter()
            let dest = slotPointer(slot)
            slotKeys[slot] = item.key
            slotBytes[slot] = byteCount
            slotHandles[slot] = handle
            keyToSlot[item.key] = slot
            scheduledCount += 1
            currentInFlight += 1
            let specWideFlag: UInt8 = byteCount > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
            toLaunch.append(
                (
                    poolSlot: slot,
                    evicted: pendingEvicted,
                    evictedPool: evictedPoolSlice,
                    reader: item.reader,
                    req: SliceReadRequest(
                        fileOffset: item.fileOffset,
                        byteCount: item.physReadBytes,
                        destination: dest,
                        lzmeshCompressedBytes: item.lzmeshCompressedBytes,
                        lzmeshRawOutputBytes: item.lzmeshRawOutputBytes,
                        causalLayer: item.key.layer,
                        causalExpertID: item.key.expert,
                        causalFlags: CausalEventFlags.nvmeSpeculative | specWideFlag,
                        preOverwriteVictimCache: (evictedPoolSlice != nil || pendingEvicted != nil) ? victimCache : nil,
                        preOverwriteVictimKey: evictedPoolSlice?.key ?? pendingEvicted?.key ?? ExpertKey(layer: 0, expert: 0),
                        preOverwriteVictimBytes: evictedPoolSlice?.byteCount ?? pendingEvicted?.byteCount ?? 0
                    ),
                    handle: handle
                ))
        }
        lock.unlock()

        for item in toLaunch {
            item.reader.beginPrefetchSlicePreEnteredAsync(item.req, into: item.handle)
        }
        return toLaunch.count
    }

    /// Stages a predicted L2 victim-cache hit directly into a `PrefetchStagingPool` physical slot off the
    /// critical path (during `moeAllReduce` / speculative router completion), so `trySatisfyCompletedPrefetches`
    /// promotes it back into L1 via an `O(1)` zero-`memcpy` integer swap (`0.2 µs` on the main thread!).
    @discardableResult
    public func tryStageFromL2(key: ExpertKey, expectedBytes: Int, l2: POSIXExpertVictimCache) -> Bool {
        guard expectedBytes > 0, l2.contains(key) else { return false }
        let useWideRing: Bool
        if isDualStride {
            if expectedBytes <= narrowByteStride {
                useWideRing = false
            } else if expectedBytes <= wideByteStride {
                useWideRing = true
            } else {
                return false
            }
        } else {
            guard expectedBytes <= narrowByteStride else { return false }
            useWideRing = false
        }

        lock.lock()
        if closed {
            lock.unlock()
            return false
        }
        if keyToSlot[key] != nil {
            lock.unlock()
            return true
        }
        let ringStart = useWideRing ? narrowSlots : 0
        let ringCount = useWideRing ? wideSlots : narrowSlots
        let cursor = useWideRing ? wideRingCursor : narrowRingCursor
        var chosen: Int? = nil
        for probe in 0..<ringCount {
            let idx = ringStart + ((cursor + probe) % ringCount)
            if slotKeys[idx] == nil && !slotClaimed[idx] && claimedHandles[idx] == nil && !slotCopying[idx] {
                chosen = idx
                break
            }
        }
        var evictedPoolSlice: (key: ExpertKey, bytes: Int)? = nil
        if chosen == nil {
            for probe in 0..<ringCount {
                let idx = ringStart + ((cursor + probe) % ringCount)
                if !slotClaimed[idx], claimedHandles[idx] == nil, !slotCopying[idx], slotHandles[idx]?.isCompleted ?? true {
                    if let oldKey = slotKeys[idx] {
                        let oldBytes = slotBytes[idx]
                        let oldHadError = slotHandles[idx]?.hasError ?? false
                        keyToSlot.removeValue(forKey: oldKey)
                        if !oldHadError && oldBytes > 0 {
                            evictedPoolSlice = (key: oldKey, bytes: oldBytes)
                        }
                    }
                    slotKeys[idx] = nil
                    slotHandles[idx] = nil
                    chosen = idx
                    break
                }
            }
        }
        guard let slot = chosen else {
            lock.unlock()
            return false
        }
        if useWideRing {
            wideRingCursor = ((slot - ringStart) + 1) % ringCount
        } else {
            narrowRingCursor = ((slot - ringStart) + 1) % ringCount
        }
        let pendingEvicted = slotEvictedL1[slot]
        slotEvictedL1[slot] = nil
        slotCopying[slot] = true
        let dest = slotPointer(slot)
        lock.unlock()

        if let evPool = evictedPoolSlice {
            l2.insert(key: evPool.key, source: UnsafeRawPointer(dest), byteCount: evPool.bytes)
        } else if let ev = pendingEvicted {
            l2.insert(key: ev.key, source: UnsafeRawPointer(dest), byteCount: ev.byteCount)
        }
        let copied = l2.tryTakeAndCopy(key: key, destination: dest, expectedBytes: expectedBytes)

        lock.lock()
        slotCopying[slot] = false
        if copied {
            if keyToSlot[key] == nil && !slotClaimed[slot] && claimedHandles[slot] == nil {
                slotKeys[slot] = key
                slotBytes[slot] = expectedBytes
                slotHandles[slot] = nil
                keyToSlot[key] = slot
                scheduledCount += 1
            }
            lock.unlock()
            return true
        }
        lock.unlock()
        return false
    }

    public func schedule(
        requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)]
    ) {
        enqueue(requests: requests, maxInFlight: maxSlots)
    }

    public func isReadyToCopy(key: ExpertKey, expectedBytes: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let slot = keyToSlot[key], slotBytes[slot] == expectedBytes else { return false }
        let h = slotHandles[slot]
        guard h?.isCompleted ?? true else { return false }
        return h?.hasError != true
    }

    public func isReadyForSwap(key: ExpertKey, callerPhysicalSlot: Int, expectedBytes: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard externalSlabBase != nil,
            let slot = keyToSlot[key],
            slotBytes[slot] == expectedBytes,
            isPhysicalSlotCompatible(poolSlot: slot, callerPhysicalSlot: callerPhysicalSlot)
        else { return false }
        let h = slotHandles[slot]
        guard h?.isCompleted ?? true else { return false }
        return h?.hasError != true
    }

    /// Non-blocking per-slot check & copy: succeeds as soon as THIS specific slice's `pread` has completed.
    public func tryCopyIfCompleted(key: ExpertKey, destination: UnsafeMutableRawPointer, expectedBytes: Int) -> Bool {
        lock.lock()
        guard let slot = keyToSlot[key], slotBytes[slot] == expectedBytes else {
            lock.unlock()
            return false
        }
        let h = slotHandles[slot]
        guard h?.isCompleted ?? true else {
            lock.unlock()
            return false
        }
        keyToSlot.removeValue(forKey: key)
        slotKeys[slot] = nil
        slotHandles[slot] = nil
        if h?.hasError == true {
            lock.unlock()
            return false
        }
        slotCopying[slot] = true
        let srcPtr = slotPointer(slot)
        servedCount += 1
        lock.unlock()
        memcpy(destination, srcPtr, expectedBytes)
        lock.lock()
        slotCopying[slot] = false
        lock.unlock()
        return true
    }

    /// Zero-`memcpy` O(1) physical-slot swap when `externalSlabBase` is active and `pread` is completed.
    /// Records `evictedL1` on the swapped-out physical slot so L2 victim archiving occurs asynchronously
    /// when `enqueueItems` or `tryStageFromL2` recycles that pool slot off the critical path.
    public func trySwapIfCompleted(
        key: ExpertKey,
        callerPhysicalSlot: Int,
        expectedBytes: Int,
        evictedL1: (key: ExpertKey, byteCount: Int)? = nil
    ) -> Int? {
        lock.lock()
        guard externalSlabBase != nil,
            let slot = keyToSlot[key],
            slotBytes[slot] == expectedBytes,
            isPhysicalSlotCompatible(poolSlot: slot, callerPhysicalSlot: callerPhysicalSlot)
        else {
            lock.unlock()
            return nil
        }
        let h = slotHandles[slot]
        guard h?.isCompleted ?? true else {
            lock.unlock()
            return nil
        }
        keyToSlot.removeValue(forKey: key)
        slotKeys[slot] = nil
        slotHandles[slot] = nil
        if h?.hasError == true {
            lock.unlock()
            return nil
        }
        let readyPhys = slotPhysicalIndices[slot]
        slotPhysicalIndices[slot] = callerPhysicalSlot
        slotEvictedL1[slot] = evictedL1
        servedCount += 1
        lock.unlock()
        return readyPhys
    }

    /// Claims an in-flight (or completed) prefetch slot and immediately exchanges its physical slab slot
    /// with `callerPhysicalSlot` while pinning `slot` until `waitClaimed(slot:)` finishes.
    public func tryClaimScheduledForSwap(
        key: ExpertKey,
        callerPhysicalSlot: Int,
        expectedBytes: Int,
        evictedL1: (key: ExpertKey, byteCount: Int)? = nil
    ) -> (poolSlot: Int, targetPhysicalSlot: Int)? {
        lock.lock()
        defer { lock.unlock() }
        guard externalSlabBase != nil,
            let slot = keyToSlot[key],
            slotBytes[slot] == expectedBytes,
            isPhysicalSlotCompatible(poolSlot: slot, callerPhysicalSlot: callerPhysicalSlot)
        else { return nil }
        keyToSlot.removeValue(forKey: key)
        slotKeys[slot] = nil
        claimedHandles[slot] = slotHandles[slot]
        slotHandles[slot] = nil
        slotClaimed[slot] = true
        let targetPhys = slotPhysicalIndices[slot]
        slotPhysicalIndices[slot] = callerPhysicalSlot
        slotEvictedL1[slot] = evictedL1
        return (slot, targetPhys)
    }

    public func isClaimedCompleted(slot: Int) -> Bool {
        lock.lock()
        let h = claimedHandles[slot]
        lock.unlock()
        return h?.isCompleted ?? true
    }

    public func waitClaimed(slot: Int) -> Bool {
        lock.lock()
        let h = claimedHandles[slot]
        lock.unlock()
        var ok = true
        if let h {
            if (try? h.wait()) == nil { ok = false }
        }
        lock.lock()
        claimedHandles[slot] = nil
        slotClaimed[slot] = false
        if ok { servedCount += 1 }
        lock.unlock()
        return ok
    }

    /// Claims an in-flight (or completed) prefetch slot so the caller waits only on this slot's handle
    /// without issuing a duplicate NVMe read.
    public func tryClaimScheduled(key: ExpertKey, expectedBytes: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        guard let slot = keyToSlot[key], slotBytes[slot] == expectedBytes else { return nil }
        keyToSlot.removeValue(forKey: key)
        slotKeys[slot] = nil
        claimedHandles[slot] = slotHandles[slot]
        slotHandles[slot] = nil
        slotClaimed[slot] = true
        return slot
    }

    public func waitAndCopyClaimed(slot: Int, destination: UnsafeMutableRawPointer, expectedBytes: Int) -> Bool {
        lock.lock()
        let h = claimedHandles[slot]
        let srcPtr = slotPointer(slot)
        lock.unlock()
        var ok = true
        if let h {
            if (try? h.wait()) == nil { ok = false }
        }
        if ok {
            memcpy(destination, srcPtr, expectedBytes)
        }
        lock.lock()
        claimedHandles[slot] = nil
        slotClaimed[slot] = false
        if ok { servedCount += 1 }
        lock.unlock()
        return ok
    }

    public func waitAndCopyIfReady(key: ExpertKey, destination: UnsafeMutableRawPointer, expectedBytes: Int) -> Bool {
        guard let slot = tryClaimScheduled(key: key, expectedBytes: expectedBytes) else { return false }
        return waitAndCopyClaimed(slot: slot, destination: destination, expectedBytes: expectedBytes)
    }
}
