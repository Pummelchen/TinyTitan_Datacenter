import Darwin
import Foundation

/// High-throughput 2-FD `F_NOCACHE` + `F_RDAHEAD=0` LBA-sorted NVMe slice reader (`V2-M0.3`).
///
/// Two persistent `pthread` workers share an LBA-sorted request batch, with even/odd sorted
/// requests assigned to `fd0` and `fd1`.  The reader also returns per-`pread` continuous-time
/// latencies so the benchmark can measure the specified p50 slice latency rather than deriving a
/// fictitious value from whole-window wall time.
public final class V2NVMeReader: @unchecked Sendable {
    public struct ReadRequest: @unchecked Sendable {
        public let fileOffset: UInt64
        public let destination: UnsafeMutableRawPointer
        public let byteCount: Int

        public init(
            fileOffset: UInt64,
            destination: UnsafeMutableRawPointer,
            byteCount: Int = V2Constants.hobbitSliceBytes
        ) {
            self.fileOffset = fileOffset
            self.destination = destination
            self.byteCount = byteCount
        }
    }

    public struct ReadTiming: Sendable {
        /// Position in the LBA-sorted batch, not the caller's original array position.
        public let requestIndex: Int
        public let fileOffset: UInt64
        public let latencyMicroseconds: Double
        public let bytesRead: Int
    }

    public enum ReaderError: Error, CustomStringConvertible, Sendable {
        case openFailed(String, Int32)
        case fcntlFailed(String, Int32)
        case allocFailed(Int)
        case invalidWindow(Int)
        case invalidBatch(String)
        case invalidOffset(UInt64)
        case invalidByteCount(Int)
        case shortRead(offset: UInt64, expected: Int, actual: Int, errno: Int32)
        case threadSpawnFailed(Int32)
        case affinityFailed(String)

        public var description: String {
            switch self {
            case .openFailed(let p, let e): return "open(\(p)) failed errno=\(e)"
            case .fcntlFailed(let op, let e): return "fcntl(\(op)) failed errno=\(e)"
            case .allocFailed(let sz): return "posix_memalign(\(sz)) failed"
            case .invalidWindow(let n): return "bounceWindowSlices must be at least 2, got \(n)"
            case .invalidBatch(let message): return "invalid NVMe batch: \(message)"
            case .invalidOffset(let offset): return "file offset \(offset) exceeds off_t range"
            case .invalidByteCount(let count): return "pread byte count must be positive, got \(count)"
            case .shortRead(let off, let exp, let act, let e):
                return "pread(off=\(off), exp=\(exp)) returned \(act) errno=\(e)"
            case .threadSpawnFailed(let e): return "pthread_create failed errno=\(e)"
            case .affinityFailed(let message): return "P-core affinity failed: \(message)"
            }
        }
    }

    private struct IndexedReadRequest: @unchecked Sendable {
        let originalIndex: Int
        let requestIndex: Int
        let request: ReadRequest
    }

    private final class WorkerContext: @unchecked Sendable {
        let workerIndex: Int
        let fd: Int32
        let affinityTag: Int32
        var mutex = pthread_mutex_t()
        var cond = pthread_cond_t()
        var hasWork = false
        var shouldStop = false
        var batch: [IndexedReadRequest] = []
        var timings: [ReadTiming] = []
        var workerError: ReaderError? = nil
        var onRequestCompleted: (@Sendable (Int) -> Void)? = nil

        init(workerIndex: Int, fd: Int32, affinityTag: Int32) {
            self.workerIndex = workerIndex
            self.fd = fd
            self.affinityTag = affinityTag
            pthread_mutex_init(&mutex, nil)
            pthread_cond_init(&cond, nil)
        }

        deinit {
            pthread_cond_destroy(&cond)
            pthread_mutex_destroy(&mutex)
        }
    }

    public let fileURL: URL
    public let bounceWindowSlices: Int
    public private(set) var bounceBuffer0: UnsafeMutableRawPointer?
    public private(set) var bounceBuffer1: UnsafeMutableRawPointer?

    private let fd0: Int32
    private let fd1: Int32
    private let fd2: Int32
    private let fd3: Int32
    private let dmaAffinityTag: Int32
    private let worker0: WorkerContext
    private let worker1: WorkerContext
    private let worker2: WorkerContext
    private let worker3: WorkerContext
    private var thread0: pthread_t?
    private var thread1: pthread_t?
    private var thread2: pthread_t?
    private var thread3: pthread_t?
    private let submitLock = NSLock()
    private let statsLock = NSLock()
    public private(set) var lastMeasuredGiBPerSecond: Double? = nil
    public private(set) var totalBytesRead: UInt64 = 0

    public init(
        fileURL: URL,
        bounceWindowSlices: Int = 16,
        dmaAffinityTag: Int32 = 3,
        allocateBounceBuffers: Bool = true
    ) throws {
        guard bounceWindowSlices >= 2,
              bounceWindowSlices <= Int.max / V2Constants.hobbitSliceBytes
        else {
            throw ReaderError.invalidWindow(bounceWindowSlices)
        }
        self.fileURL = fileURL
        self.bounceWindowSlices = bounceWindowSlices
        self.dmaAffinityTag = dmaAffinityTag

        let d0 = open(fileURL.path, O_RDONLY)
        guard d0 >= 0 else { throw ReaderError.openFailed(fileURL.path, errno) }
        if fcntl(d0, F_NOCACHE, 1) == -1 {
            let e = errno
            close(d0)
            throw ReaderError.fcntlFailed("F_NOCACHE fd0", e)
        }
        if fcntl(d0, F_RDAHEAD, 0) == -1 {
            let e = errno
            close(d0)
            throw ReaderError.fcntlFailed("F_RDAHEAD fd0", e)
        }

        let d1 = open(fileURL.path, O_RDONLY)
        guard d1 >= 0 else {
            let e = errno
            close(d0)
            throw ReaderError.openFailed(fileURL.path, e)
        }
        if fcntl(d1, F_NOCACHE, 1) == -1 {
            let e = errno
            close(d0); close(d1)
            throw ReaderError.fcntlFailed("F_NOCACHE fd1", e)
        }
        if fcntl(d1, F_RDAHEAD, 0) == -1 {
            let e = errno
            close(d0); close(d1)
            throw ReaderError.fcntlFailed("F_RDAHEAD fd1", e)
        }

        let d2 = open(fileURL.path, O_RDONLY)
        guard d2 >= 0 else {
            let e = errno
            close(d0); close(d1)
            throw ReaderError.openFailed(fileURL.path, e)
        }
        if fcntl(d2, F_NOCACHE, 1) == -1 || fcntl(d2, F_RDAHEAD, 0) == -1 {
            let e = errno
            close(d0); close(d1); close(d2)
            throw ReaderError.fcntlFailed("F_NOCACHE/F_RDAHEAD fd2", e)
        }
        let d3 = open(fileURL.path, O_RDONLY)
        guard d3 >= 0 else {
            let e = errno
            close(d0); close(d1); close(d2)
            throw ReaderError.openFailed(fileURL.path, e)
        }
        if fcntl(d3, F_NOCACHE, 1) == -1 || fcntl(d3, F_RDAHEAD, 0) == -1 {
            let e = errno
            close(d0); close(d1); close(d2); close(d3)
            throw ReaderError.fcntlFailed("F_NOCACHE/F_RDAHEAD fd3", e)
        }

        let bounceBytes = bounceWindowSlices * V2Constants.hobbitSliceBytes
        var p0: UnsafeMutableRawPointer?
        var p1: UnsafeMutableRawPointer?
        if allocateBounceBuffers {
            if posix_memalign(&p0, V2Constants.pageSize, bounceBytes) != 0 || p0 == nil {
                close(d0); close(d1); close(d2); close(d3)
                throw ReaderError.allocFailed(bounceBytes)
            }
            if posix_memalign(&p1, V2Constants.pageSize, bounceBytes) != 0 || p1 == nil {
                free(p0)
                close(d0); close(d1); close(d2); close(d3)
                throw ReaderError.allocFailed(bounceBytes)
            }
            memset(p0!, 0, bounceBytes)
            memset(p1!, 0, bounceBytes)
        }

        self.fd0 = d0
        self.fd1 = d1
        self.fd2 = d2
        self.fd3 = d3
        self.bounceBuffer0 = p0
        self.bounceBuffer1 = p1
        self.worker0 = WorkerContext(workerIndex: 0, fd: d0, affinityTag: dmaAffinityTag)
        self.worker1 = WorkerContext(workerIndex: 1, fd: d1, affinityTag: dmaAffinityTag)
        self.worker2 = WorkerContext(workerIndex: 2, fd: d2, affinityTag: dmaAffinityTag)
        self.worker3 = WorkerContext(workerIndex: 3, fd: d3, affinityTag: dmaAffinityTag)

        self.thread0 = try Self.spawnWorker(context: worker0)
        do {
            self.thread1 = try Self.spawnWorker(context: worker1)
            self.thread2 = try Self.spawnWorker(context: worker2)
            self.thread3 = try Self.spawnWorker(context: worker3)
        } catch {
            Self.stopWorker(context: worker0, thread: thread0)
            Self.stopWorker(context: worker1, thread: thread1)
            Self.stopWorker(context: worker2, thread: thread2)
            free(p0!); free(p1!)
            close(d0); close(d1); close(d2); close(d3)
            throw error
        }
    }

    /// Releases the startup-only bounce buffers to reclaim POSIX footprint once
    /// warm-expert preload finishes (runtime reads write directly to caller destinations).
    public func releaseBounceBuffers() {
        if let p = bounceBuffer0 { free(p); bounceBuffer0 = nil }
        if let p = bounceBuffer1 { free(p); bounceBuffer1 = nil }
    }

    deinit {
        Self.stopWorker(context: worker0, thread: thread0)
        Self.stopWorker(context: worker1, thread: thread1)
        Self.stopWorker(context: worker2, thread: thread2)
        Self.stopWorker(context: worker3, thread: thread3)
        if let bounceBuffer0 { free(bounceBuffer0) }
        if let bounceBuffer1 { free(bounceBuffer1) }
        close(fd0)
        close(fd1)
        close(fd2)
        close(fd3)
    }

    /// Sorts requests by ascending physical file offset, splits even/odd sorted positions across
    /// the two persistent workers, and waits for both.  Returned timings are in sorted-batch order.
    @discardableResult
    public func readBatchLBASorted(_ requests: [ReadRequest]) throws -> [ReadTiming] {
        try readBatchLBASortedImpl(requests, onRequestCompleted: nil)
    }

    /// Same as `readBatchLBASorted(_:)`, invoking `onRequestCompleted(originalRequestIndex)`
    /// from the worker thread immediately after each individual `pread` succeeds so callers
    /// can publish slices progressively instead of waiting for the whole batch.
    @discardableResult
    public func readBatchLBASorted(
        _ requests: [ReadRequest],
        onRequestCompleted: @escaping @Sendable (Int) -> Void
    ) throws -> [ReadTiming] {
        try readBatchLBASortedImpl(requests, onRequestCompleted: onRequestCompleted)
    }

    @discardableResult
    private func readBatchLBASortedImpl(
        _ requests: [ReadRequest],
        onRequestCompleted: (@Sendable (Int) -> Void)?
    ) throws -> [ReadTiming] {
        guard !requests.isEmpty else { return [] }
        guard requests.count <= bounceWindowSlices else {
            throw ReaderError.invalidBatch(
                "batch \(requests.count) exceeds bounce window \(bounceWindowSlices)"
            )
        }
        for request in requests {
            guard request.byteCount > 0 else {
                throw ReaderError.invalidByteCount(request.byteCount)
            }
            let maxOffset = UInt64(Int64.max)
            guard request.fileOffset <= maxOffset else {
                throw ReaderError.invalidOffset(request.fileOffset)
            }
            guard UInt64(request.byteCount - 1) <= maxOffset - request.fileOffset else {
                throw ReaderError.invalidOffset(request.fileOffset)
            }
        }

        submitLock.lock()
        defer { submitLock.unlock() }

        // Single-request fast path: avoid waking both persistent P-core worker
        // threads via condvars for the common case of one synchronous exact
        // cold slice read (or one predicted prefetch slice).
        if requests.count == 1 {
            let req = requests[0]
            let start = V2Trace.continuousTimeMicroseconds()
            var done = 0
            while done < req.byteCount {
                let r = pread(
                    fd0,
                    req.destination.advanced(by: done),
                    req.byteCount - done,
                    off_t(req.fileOffset) + off_t(done)
                )
                if r <= 0 {
                    throw ReaderError.shortRead(
                        offset: req.fileOffset,
                        expected: req.byteCount,
                        actual: done + max(0, r),
                        errno: errno
                    )
                }
                done += r
            }
            let elapsed = max(1.0, V2Trace.continuousTimeMicroseconds() - start)
            let gibPerSec = (Double(done) / 1_073_741_824.0) / (elapsed / 1_000_000.0)
            statsLock.lock()
            totalBytesRead &+= UInt64(done)
            lastMeasuredGiBPerSecond = gibPerSec
            statsLock.unlock()
            onRequestCompleted?(0)
            return [
                ReadTiming(
                    requestIndex: 0,
                    fileOffset: req.fileOffset,
                    latencyMicroseconds: elapsed,
                    bytesRead: done
                )
            ]
        }

        let ordered = requests.enumerated().sorted { lhs, rhs in
            if lhs.element.fileOffset != rhs.element.fileOffset {
                return lhs.element.fileOffset < rhs.element.fileOffset
            }
            return lhs.offset < rhs.offset
        }
        let sorted = ordered.enumerated().map { position, item in
            IndexedReadRequest(originalIndex: item.offset, requestIndex: position, request: item.element)
        }
        var buckets = [[IndexedReadRequest]](repeating: [], count: 4)
        for (index, request) in sorted.enumerated() {
            buckets[index & 3].append(request)
        }

        let batchStartUs = V2Trace.continuousTimeMicroseconds()
        let skipEmptyWorkers = ProcessInfo.processInfo.environment["TTDD_V3_NVME_SKIP_EMPTY"] != "0"
        if skipEmptyWorkers {
            if !buckets[0].isEmpty { Self.dispatch(to: worker0, batch: buckets[0], onRequestCompleted: onRequestCompleted) }
            if !buckets[1].isEmpty { Self.dispatch(to: worker1, batch: buckets[1], onRequestCompleted: onRequestCompleted) }
            if !buckets[2].isEmpty { Self.dispatch(to: worker2, batch: buckets[2], onRequestCompleted: onRequestCompleted) }
            if !buckets[3].isEmpty { Self.dispatch(to: worker3, batch: buckets[3], onRequestCompleted: onRequestCompleted) }
            let result0 = buckets[0].isEmpty ? (error: nil, timings: [ReadTiming]()) : Self.waitIdle(context: worker0)
            let result1 = buckets[1].isEmpty ? (error: nil, timings: [ReadTiming]()) : Self.waitIdle(context: worker1)
            let result2 = buckets[2].isEmpty ? (error: nil, timings: [ReadTiming]()) : Self.waitIdle(context: worker2)
            let result3 = buckets[3].isEmpty ? (error: nil, timings: [ReadTiming]()) : Self.waitIdle(context: worker3)
            let batchElapsedUs = max(1.0, V2Trace.continuousTimeMicroseconds() - batchStartUs)
            if let error = result0.error { throw error }
            if let error = result1.error { throw error }
            if let error = result2.error { throw error }
            if let error = result3.error { throw error }
            var merged = result0.timings
            merged.append(contentsOf: result1.timings)
            merged.append(contentsOf: result2.timings)
            merged.append(contentsOf: result3.timings)
            merged.sort { $0.requestIndex < $1.requestIndex }
            let bytes = merged.reduce(0) { $0 + $1.bytesRead }
            if bytes > 0 {
                let gibPerSec = (Double(bytes) / 1_073_741_824.0) / (batchElapsedUs / 1_000_000.0)
                statsLock.lock()
                totalBytesRead &+= UInt64(bytes)
                lastMeasuredGiBPerSecond = gibPerSec
                statsLock.unlock()
            }
            return merged
        }
        Self.dispatch(to: worker0, batch: buckets[0], onRequestCompleted: onRequestCompleted)
        Self.dispatch(to: worker1, batch: buckets[1], onRequestCompleted: onRequestCompleted)
        Self.dispatch(to: worker2, batch: buckets[2], onRequestCompleted: onRequestCompleted)
        Self.dispatch(to: worker3, batch: buckets[3], onRequestCompleted: onRequestCompleted)
        let result0 = Self.waitIdle(context: worker0)
        let result1 = Self.waitIdle(context: worker1)
        let result2 = Self.waitIdle(context: worker2)
        let result3 = Self.waitIdle(context: worker3)
        let batchElapsedUs = max(1.0, V2Trace.continuousTimeMicroseconds() - batchStartUs)
        if let error = result0.error { throw error }
        if let error = result1.error { throw error }
        if let error = result2.error { throw error }
        if let error = result3.error { throw error }
        var merged = result0.timings
        merged.append(contentsOf: result1.timings)
        merged.append(contentsOf: result2.timings)
        merged.append(contentsOf: result3.timings)
        merged.sort { $0.requestIndex < $1.requestIndex }
        let bytes = merged.reduce(0) { $0 + $1.bytesRead }
        if bytes > 0 {
            let gibPerSec = (Double(bytes) / 1_073_741_824.0) / (batchElapsedUs / 1_000_000.0)
            statsLock.lock()
            totalBytesRead &+= UInt64(bytes)
            lastMeasuredGiBPerSecond = gibPerSec
            statsLock.unlock()
        }
        return merged
    }

    public func latestThroughputGiBPerSecond() -> Double? {
        statsLock.lock()
        defer { statsLock.unlock() }
        return lastMeasuredGiBPerSecond
    }

    private static func spawnWorker(context: WorkerContext) throws -> pthread_t {
        var attr = pthread_attr_t()
        pthread_attr_init(&attr)
        defer { pthread_attr_destroy(&attr) }
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0)

        let retained = Unmanaged.passRetained(context).toOpaque()
        var tid: pthread_t?
        let rc = pthread_create(
            &tid,
            &attr,
            { rawPtr -> UnsafeMutableRawPointer? in
                let ctx = Unmanaged<WorkerContext>.fromOpaque(rawPtr).takeRetainedValue()
                pthread_setname_np("ttdd.v2.nvme.\(ctx.workerIndex)")
                let affinityError = V2ThreadTopology.pinCurrentThreadToPCoreForV2(
                    affinityTag: ctx.affinityTag,
                    qos: QOS_CLASS_USER_INITIATED
                )
                while true {
                    pthread_mutex_lock(&ctx.mutex)
                    while !ctx.hasWork && !ctx.shouldStop {
                        pthread_cond_wait(&ctx.cond, &ctx.mutex)
                    }
                    if ctx.shouldStop && !ctx.hasWork {
                        pthread_mutex_unlock(&ctx.mutex)
                        break
                    }
                    let jobs = ctx.batch
                    ctx.batch.removeAll(keepingCapacity: true)
                    pthread_mutex_unlock(&ctx.mutex)

                    var firstErr: ReaderError? = affinityError.map(ReaderError.affinityFailed)
                    var timings: [ReadTiming] = []
                    if firstErr == nil {
                        timings.reserveCapacity(jobs.count)
                        for job in jobs {
                        let req = job.request
                        let start = V2Trace.continuousTimeMicroseconds()
                        var done = 0
                        while done < req.byteCount {
                            let r = pread(
                                ctx.fd,
                                req.destination.advanced(by: done),
                                req.byteCount - done,
                                off_t(req.fileOffset) + off_t(done)
                            )
                            if r <= 0 {
                                firstErr = .shortRead(
                                    offset: req.fileOffset,
                                    expected: req.byteCount,
                                    actual: done + max(0, r),
                                    errno: errno
                                )
                                break
                            }
                            done += r
                        }
                        let end = V2Trace.continuousTimeMicroseconds()
                        timings.append(
                            ReadTiming(
                                requestIndex: job.requestIndex,
                                fileOffset: req.fileOffset,
                                latencyMicroseconds: max(0.0, end - start),
                                bytesRead: done
                            )
                        )
                            if firstErr == nil {
                                ctx.onRequestCompleted?(job.originalIndex)
                            }
                            if firstErr != nil { break }
                        }
                    }

                    pthread_mutex_lock(&ctx.mutex)
                    ctx.workerError = firstErr
                    ctx.timings = timings
                    ctx.hasWork = false
                    pthread_cond_broadcast(&ctx.cond)
                    pthread_mutex_unlock(&ctx.mutex)
                }
                return nil
            },
            retained
        )
        guard rc == 0, let tid else {
            Unmanaged<WorkerContext>.fromOpaque(retained).release()
            throw ReaderError.threadSpawnFailed(rc)
        }
        return tid
    }

    private static func dispatch(
        to ctx: WorkerContext,
        batch: [IndexedReadRequest],
        onRequestCompleted: (@Sendable (Int) -> Void)?
    ) {
        pthread_mutex_lock(&ctx.mutex)
        ctx.batch = batch
        ctx.timings = []
        ctx.workerError = nil
        ctx.onRequestCompleted = onRequestCompleted
        ctx.hasWork = !batch.isEmpty
        if ctx.hasWork { pthread_cond_signal(&ctx.cond) }
        pthread_mutex_unlock(&ctx.mutex)
    }

    private static func waitIdle(context ctx: WorkerContext) -> (error: ReaderError?, timings: [ReadTiming]) {
        pthread_mutex_lock(&ctx.mutex)
        while ctx.hasWork {
            pthread_cond_wait(&ctx.cond, &ctx.mutex)
        }
        let error = ctx.workerError
        let timings = ctx.timings
        ctx.onRequestCompleted = nil
        pthread_mutex_unlock(&ctx.mutex)
        return (error, timings)
    }

    private static func stopWorker(context ctx: WorkerContext, thread: pthread_t?) {
        pthread_mutex_lock(&ctx.mutex)
        ctx.shouldStop = true
        pthread_cond_signal(&ctx.cond)
        pthread_mutex_unlock(&ctx.mutex)
        if let thread {
            pthread_join(thread, nil)
        }
    }
}
