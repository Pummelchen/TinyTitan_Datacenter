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

/// Persistent per-slice ring staging pool for multi-layer asynchronous F_NOCACHE NVMe prefetching.
/// Each slot tracks its own `NVMeAsyncReadHandle` so completed prefetches can be consumed immediately
/// without waiting for later-layer (`L+2`) prefetches, and ready slots persist across layers until consumed
/// or evicted FIFO.
public final class PrefetchStagingPool: @unchecked Sendable {
    private let maxSlots: Int
    private let slotByteStride: Int
    private let externalSlabBase: UnsafeMutableRawPointer?
    private let storage: UnsafeMutableRawPointer?
    private let lock = NSLock()
    private var slotPhysicalIndices: [Int]
    private var slotKeys: [ExpertKey?]
    private var slotBytes: [Int]
    private var slotHandles: [NVMeAsyncReadHandle?]
    private var claimedHandles: [NVMeAsyncReadHandle?]
    private var slotClaimed: [Bool]
    private var slotCopying: [Bool]
    private var keyToSlot: [ExpertKey: Int] = [:]
    private var ringCursor: Int = 0
    private static let cancelStaleEnabled =
        ProcessInfo.processInfo.environment["TTDD_CANCEL_STALE_PF"] != "0"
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
        self.slotByteStride = slotByteStride
        if let extBase = externalSlabBase, initialPhysicalSlots.count == maxSlots {
            self.externalSlabBase = extBase
            self.storage = nil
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
    }

    deinit {
        for h in slotHandles { try? h?.wait() }
        for h in claimedHandles { try? h?.wait() }
        storage?.deallocate()
    }

    @inline(__always)
    private func slotPointer(_ slot: Int) -> UnsafeMutableRawPointer {
        if let extBase = externalSlabBase {
            return extBase.advanced(by: slotPhysicalIndices[slot] * slotByteStride)
        }
        return storage!.advanced(by: slot * slotByteStride)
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
                keyToSlot.removeValue(forKey: key)
                slotKeys[i] = nil
                slotBytes[i] = 0
                slotHandles[i] = nil
                cancelledCount += 1
            }
        }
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
    public func enqueue(
        requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)],
        maxInFlight: Int = 6
    ) {
        guard !requests.isEmpty else { return }
        var toLaunch: [(NVMeSliceReader, SliceReadRequest, NVMeAsyncReadHandle)] = []
        toLaunch.reserveCapacity(requests.count)

        lock.lock()
        var currentInFlight = 0
        for i in 0..<maxSlots {
            if let h = slotHandles[i], !h.isCompleted { currentInFlight += 1 }
            if let ch = claimedHandles[i], !ch.isCompleted { currentInFlight += 1 }
        }
        for item in requests {
            if currentInFlight >= maxInFlight { break }
            guard item.byteCount <= slotByteStride, keyToSlot[item.key] == nil else { continue }
            var chosen: Int? = nil
            // 1) Prefer an empty, unclaimed slot
            for probe in 0..<maxSlots {
                let idx = (ringCursor + probe) % maxSlots
                if slotKeys[idx] == nil && !slotClaimed[idx] && claimedHandles[idx] == nil && !slotCopying[idx] {
                    chosen = idx
                    break
                }
            }
            // 2) Otherwise evict the oldest completed & unclaimed slot
            if chosen == nil {
                for probe in 0..<maxSlots {
                    let idx = (ringCursor + probe) % maxSlots
                    if !slotClaimed[idx], claimedHandles[idx] == nil, !slotCopying[idx], (slotHandles[idx]?.isCompleted ?? true) {
                        if let oldKey = slotKeys[idx] {
                            keyToSlot.removeValue(forKey: oldKey)
                        }
                        slotKeys[idx] = nil
                        slotHandles[idx] = nil
                        chosen = idx
                        break
                    }
                }
            }
            guard let slot = chosen else { break }
            ringCursor = (slot + 1) % maxSlots
            let handle = NVMeAsyncReadHandle()
            handle.enter()
            let dest = slotPointer(slot)
            slotKeys[slot] = item.key
            slotBytes[slot] = item.byteCount
            slotHandles[slot] = handle
            keyToSlot[item.key] = slot
            scheduledCount += 1
            currentInFlight += 1
            toLaunch.append((
                item.reader,
                SliceReadRequest(fileOffset: item.fileOffset, byteCount: item.byteCount, destination: dest),
                handle
            ))
        }
        lock.unlock()

        for (reader, req, handle) in toLaunch {
            reader.beginPrefetchSlicePreEnteredAsync(req, into: handle)
        }
    }

    public func schedule(
        requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)]
    ) {
        enqueue(requests: requests, maxInFlight: maxSlots)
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
    public func trySwapIfCompleted(
        key: ExpertKey, callerPhysicalSlot: Int, expectedBytes: Int
    ) -> Int? {
        lock.lock()
        guard externalSlabBase != nil,
              let slot = keyToSlot[key],
              slotBytes[slot] == expectedBytes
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
        servedCount += 1
        lock.unlock()
        return readyPhys
    }

    /// Claims an in-flight (or completed) prefetch slot and immediately exchanges its physical slab slot
    /// with `callerPhysicalSlot` while pinning `slot` until `waitClaimed(slot:)` finishes.
    public func tryClaimScheduledForSwap(
        key: ExpertKey, callerPhysicalSlot: Int, expectedBytes: Int
    ) -> (poolSlot: Int, targetPhysicalSlot: Int)? {
        lock.lock()
        defer { lock.unlock() }
        guard externalSlabBase != nil,
              let slot = keyToSlot[key],
              slotBytes[slot] == expectedBytes
        else { return nil }
        keyToSlot.removeValue(forKey: key)
        slotKeys[slot] = nil
        claimedHandles[slot] = slotHandles[slot]
        slotHandles[slot] = nil
        slotClaimed[slot] = true
        let targetPhys = slotPhysicalIndices[slot]
        slotPhysicalIndices[slot] = callerPhysicalSlot
        return (slot, targetPhys)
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
