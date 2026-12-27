import Foundation
import Core

internal struct StagedReadPlan: @unchecked Sendable {
    let reader: NVMeSliceReader
    let fileOffset: UInt64
    let logicalSlotBytes: Int
    let physReadBytes: Int
    let lzmeshCompressedBytes: Int
    let lzmeshRawOutputBytes: Int
}

internal struct LookaheadRequest: Sendable {
    let key: ExpertKey
    let priority: UInt8
}

internal struct LookaheadStats: Equatable, Sendable {
    var submitted = 0
    var deduped = 0
    var read = 0
    var bytes = 0
    var cancelled = 0
    var consumed = 0
    var evictedUnused = 0
}

/// Asynchronous predicted-expert reader that writes directly into the mmap L2
/// victim cache. `workers` bounds concurrent reads; `maxInflight` can only
/// reduce it. Demand traffic uses the reader's separate priority path; while
/// a demand load is active only priority-0 (prefill L+1) lookahead may start.
internal final class LookaheadStager: @unchecked Sendable {
    private struct Job {
        let key: ExpertKey
        let priority: UInt8
        let generation: UInt64
    }

    private let l2: POSIXExpertVictimCache
    private let readerFor: @Sendable (ExpertKey) -> StagedReadPlan?
    private let isResident: @Sendable (ExpertKey) -> Bool
    private let maxQueued: Int
    private let maxConcurrent: Int
    private let readQueue = DispatchQueue(
        label: "ttdd.lookahead.reads", qos: .utility, attributes: .concurrent)
    private let condition = NSCondition()
    private var pending: [Job] = []
    private var pendingKeys: Set<ExpertKey> = []
    private var inFlightKeys: Set<ExpertKey> = []
    private var stagedKeys: Set<ExpertKey> = []
    private var inFlight = 0
    private var demandActive = false
    private var closed = false
    private var statistics = LookaheadStats()

    init(
        l2: POSIXExpertVictimCache,
        readerFor: @escaping @Sendable (ExpertKey) -> StagedReadPlan?,
        isResident: @escaping @Sendable (ExpertKey) -> Bool,
        workers: Int = 2,
        maxQueued: Int = 512,
        maxInflight: Int = 4
    ) {
        self.l2 = l2
        self.readerFor = readerFor
        self.isResident = isResident
        self.maxQueued = max(1, maxQueued)
        self.maxConcurrent = max(1, min(workers, maxInflight))
    }

    var stats: LookaheadStats {
        condition.lock()
        defer { condition.unlock() }
        return statistics
    }

    func submit(_ requests: [LookaheadRequest], generation: UInt64) {
        condition.lock()
        if closed {
            condition.unlock()
            return
        }
        sweepEvictedLocked()
        for request in requests {
            statistics.submitted += 1
            if pendingKeys.contains(request.key) || inFlightKeys.contains(request.key)
                || stagedKeys.contains(request.key) || isResident(request.key)
                || pending.count >= maxQueued
            {
                statistics.deduped += 1
                continue
            }
            pending.append(
                Job(key: request.key, priority: request.priority, generation: generation))
            pendingKeys.insert(request.key)
        }
        condition.unlock()
        pump()
    }

    func contains(_ key: ExpertKey) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        sweepEvictedLocked()
        return pendingKeys.contains(key) || inFlightKeys.contains(key)
            || stagedKeys.contains(key) || isResident(key)
    }

    func setDemandActive(_ active: Bool) {
        condition.lock()
        demandActive = active
        condition.unlock()
        pump()
    }

    func cancel(generation: UInt64) {
        condition.lock()
        var kept: [Job] = []
        kept.reserveCapacity(pending.count)
        for job in pending {
            if job.generation <= generation {
                pendingKeys.remove(job.key)
                statistics.cancelled += 1
            } else {
                kept.append(job)
            }
        }
        pending = kept
        condition.unlock()
    }

    func cancelLayersBelow(_ layer: UInt8) {
        condition.lock()
        var kept: [Job] = []
        kept.reserveCapacity(pending.count)
        for job in pending {
            if job.key.layer < layer {
                pendingKeys.remove(job.key)
                statistics.cancelled += 1
            } else {
                kept.append(job)
            }
        }
        pending = kept
        for key in Array(stagedKeys) where key.layer < layer {
            stagedKeys.remove(key)
            l2.unprotectKey(key)
            statistics.evictedUnused += 1
        }
        condition.unlock()
    }

    func noteConsumed(_ key: ExpertKey) {
        var consumed = false
        condition.lock()
        if stagedKeys.remove(key) != nil {
            statistics.consumed += 1
            consumed = true
        }
        condition.unlock()
        if consumed {
            l2.unprotectKey(key)
        }
    }

    private func sweepEvictedLocked() {
        for key in Array(stagedKeys) where !l2.contains(key) {
            stagedKeys.remove(key)
            l2.unprotectKey(key)
            statistics.evictedUnused += 1
        }
    }

    private func pump() {
        while true {
            var job: Job?
            condition.lock()
            if inFlight < maxConcurrent {
                job = popEligibleLocked()
            }
            condition.unlock()
            guard let job else { return }
            readQueue.async { [weak self] in
                self?.execute(job)
            }
        }
    }

    private func popEligibleLocked() -> Job? {
        var bestIndex: Int?
        for (index, job) in pending.enumerated() {
            if demandActive && job.priority != 0 { continue }
            if let current = bestIndex, pending[current].priority <= job.priority { continue }
            bestIndex = index
        }
        guard let index = bestIndex else { return nil }
        let job = pending.remove(at: index)
        pendingKeys.remove(job.key)
        inFlightKeys.insert(job.key)
        inFlight += 1
        return job
    }

    private func execute(_ job: Job) {
        guard let plan = readerFor(job.key),
            let destination = l2.reserveForDirectWrite(
                key: job.key, byteCount: plan.logicalSlotBytes)
        else {
            finish(job)
            return
        }
        let request = SliceReadRequest(
            fileOffset: plan.fileOffset,
            byteCount: plan.physReadBytes,
            destination: destination,
            lzmeshCompressedBytes: plan.lzmeshCompressedBytes,
            lzmeshRawOutputBytes: plan.lzmeshRawOutputBytes
        )
        let handle = NVMeAsyncReadHandle()
        plan.reader.beginPrefetchSliceAsync(request, into: handle)
        do {
            try handle.wait()
            l2.commitDirectWrite(key: job.key)
            l2.protectKey(job.key)
            condition.lock()
            stagedKeys.insert(job.key)
            statistics.read += 1
            statistics.bytes += plan.physReadBytes
            condition.unlock()
        } catch {
            l2.abortDirectWrite(key: job.key)
        }
        finish(job)
    }

    func shutdownAndDrain() {
        condition.lock()
        closed = true
        for job in pending {
            pendingKeys.remove(job.key)
            statistics.cancelled += 1
        }
        pending.removeAll()
        while inFlight > 0 {
            condition.wait()
        }
        condition.unlock()
    }

    private func finish(_ job: Job) {
        condition.lock()
        inFlightKeys.remove(job.key)
        inFlight = max(0, inFlight - 1)
        if inFlight == 0 {
            condition.broadcast()
        }
        let isClosed = closed
        condition.unlock()
        if !isClosed {
            pump()
        }
    }
}
