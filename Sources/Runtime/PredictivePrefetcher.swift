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

/// Thread-safe, 16 KiB-aligned staging pool for Phase B1 asynchronous F_NOCACHE NVMe prefetching.
public final class PrefetchStagingPool: @unchecked Sendable {
    private let maxSlots: Int
    private let slotByteStride: Int
    private let storage: UnsafeMutableRawPointer
    private let queue = DispatchQueue(label: "ttdd.nvme.prefetch", qos: .userInitiated)
    private let lock = NSLock()
    private let group = DispatchGroup()
    private var ready: [ExpertKey: (slot: Int, byteCount: Int)] = [:]
    public private(set) var scheduledCount = 0
    public private(set) var servedCount = 0

    public init(maxSlots: Int = 6, slotByteStride: Int) {
        self.maxSlots = maxSlots
        self.slotByteStride = slotByteStride
        self.storage = UnsafeMutableRawPointer.allocate(byteCount: maxSlots * slotByteStride, alignment: 16_384)
    }

    deinit {
        group.wait()
        storage.deallocate()
    }

    public func schedule(
        requests: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)]
    ) {
        group.wait()
        let capped = Array(requests.prefix(maxSlots))
        lock.lock()
        ready.removeAll(keepingCapacity: true)
        lock.unlock()
        guard !capped.isEmpty else { return }

        lock.lock()
        scheduledCount += capped.count
        lock.unlock()
        group.enter()
        queue.async { [self] in
            defer { self.group.leave() }
            var grouped: [ObjectIdentifier: (NVMeSliceReader, [SliceReadRequest], [(ExpertKey, Int, Int)])] = [:]
            for (slot, item) in capped.enumerated() {
                guard item.byteCount <= self.slotByteStride else { continue }
                let dest = self.storage.advanced(by: slot * self.slotByteStride)
                let req = SliceReadRequest(fileOffset: item.fileOffset, byteCount: item.byteCount, destination: dest)
                let id = ObjectIdentifier(item.reader)
                if var entry = grouped[id] {
                    entry.1.append(req)
                    entry.2.append((item.key, slot, item.byteCount))
                    grouped[id] = entry
                } else {
                    grouped[id] = (item.reader, [req], [(item.key, slot, item.byteCount)])
                }
            }
            for (_, (reader, readReqs, meta)) in grouped {
                if (try? reader.readBatch(readReqs)) != nil {
                    self.lock.lock()
                    for (key, slot, byteCount) in meta {
                        self.ready[key] = (slot, byteCount)
                    }
                    self.lock.unlock()
                }
            }
        }
    }

    public func waitAndCopyIfReady(key: ExpertKey, destination: UnsafeMutableRawPointer, expectedBytes: Int) -> Bool {
        group.wait()
        lock.lock()
        let entry = ready.removeValue(forKey: key)
        lock.unlock()
        guard let entry, entry.byteCount == expectedBytes else { return false }
        memcpy(destination, storage.advanced(by: entry.slot * slotByteStride), expectedBytes)
        lock.lock()
        servedCount += 1
        lock.unlock()
        return true
    }
}
