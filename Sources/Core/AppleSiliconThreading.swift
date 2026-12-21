import Darwin
import Foundation

/// Pins latency-critical TTDD threads onto Apple Silicon Performance Cores (Avalanche P-cluster)
/// with distinct Mach `THREAD_AFFINITY_POLICY` tags so decode, raw-L2 ring receivers, and ANE/NVMe
/// drivers never collide on one core or drift onto Blizzard E-cores.
public enum AppleSiliconThreading {
    public static let pCorePinningEnabled =
        ProcessInfo.processInfo.environment["TTDD_PCORE_PIN"] != "0"

    public static func configureProcessThreading() {
        setenv("VECLIB_MAXIMUM_THREADS", "1", 1)
        setenv("BNNS_MAX_THREADS", "1", 1)
    }

    public static func pinCurrentThreadToPCore(affinityTag: Int32) {
        guard pCorePinningEnabled else {
            _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
            return
        }
        _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        var cluster: CChar = CChar(UInt8(ascii: "P"))
        _ = sysctlbyname("kern.sched_thread_bind_cluster_type", nil, nil, &cluster, 1)
        if affinityTag > 0 {
            var policy = thread_affinity_policy_data_t(affinity_tag: affinityTag)
            let count = mach_msg_type_number_t(
                MemoryLayout<thread_affinity_policy_data_t>.size / MemoryLayout<integer_t>.size
            )
            let selfPort = mach_thread_self()
            defer { mach_port_deallocate(mach_task_self_, selfPort) }
            _ = withUnsafeMutablePointer(to: &policy) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                    thread_policy_set(selfPort, thread_policy_flavor_t(THREAD_AFFINITY_POLICY), intPtr, count)
                }
            }
        }
    }
}

/// Persistent single-thread FIFO worker backed by a real `pthread` pinned to the Apple Silicon
/// Avalanche P-cluster (`QOS_CLASS_USER_INTERACTIVE` + Mach `THREAD_AFFINITY_POLICY`), with an optional
/// bounded micro-spin window before parking in `pthread_cond_wait` so back-to-back collective hops
/// avoid `libdispatch` worker-pool thread hops and kernel wakeup jitter.
public final class PinnedSerialWorker: @unchecked Sendable {
    private static let timebaseScale: (numer: UInt64, denom: UInt64) = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return (UInt64(info.numer), UInt64(max(1, info.denom)))
    }()

    @inline(__always)
    private static func nowNanoseconds() -> UInt64 {
        let ticks = mach_absolute_time()
        let numer = timebaseScale.numer
        let denom = timebaseScale.denom
        if numer == denom { return ticks }
        return (ticks &* numer) / denom
    }

    public let label: String
    public let affinityTag: Int32
    public let spinMicroseconds: UInt64

    private let mutex: UnsafeMutablePointer<pthread_mutex_t>
    private let cond: UnsafeMutablePointer<pthread_cond_t>
    private var thread: pthread_t?
    private var queue: [() -> Void] = []
    private var head: Int = 0
    private var stopping = false
    private var joined = false
    private var workerThreadID: UInt64 = 0

    public init(
        label: String,
        affinityTag: Int32,
        spinMicroseconds: UInt64 = 0
    ) {
        self.label = label
        self.affinityTag = affinityTag
        self.spinMicroseconds = spinMicroseconds
        self.mutex = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
        self.cond = UnsafeMutablePointer<pthread_cond_t>.allocate(capacity: 1)
        pthread_mutex_init(self.mutex, nil)
        pthread_cond_init(self.cond, nil)
        self.queue.reserveCapacity(16)

        let readySem = DispatchSemaphore(value: 0)
        let retainedSelf = Unmanaged.passRetained(self).toOpaque()
        var attr = pthread_attr_t()
        pthread_attr_init(&attr)
        _ = pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0)

        final class StartContext: @unchecked Sendable {
            let ownerPtr: UnsafeMutableRawPointer
            let ready: DispatchSemaphore
            init(ownerPtr: UnsafeMutableRawPointer, ready: DispatchSemaphore) {
                self.ownerPtr = ownerPtr
                self.ready = ready
            }
        }
        let ctxPtr = Unmanaged.passRetained(StartContext(ownerPtr: retainedSelf, ready: readySem)).toOpaque()
        var created: pthread_t?
        let rc = pthread_create(
            &created,
            &attr,
            { rawCtx -> UnsafeMutableRawPointer? in
                let startCtx = Unmanaged<StartContext>.fromOpaque(rawCtx).takeRetainedValue()
                let worker = Unmanaged<PinnedSerialWorker>.fromOpaque(startCtx.ownerPtr).takeRetainedValue()
                worker.runLoop(ready: startCtx.ready)
                return nil
            },
            ctxPtr
        )
        pthread_attr_destroy(&attr)
        if rc == 0, let created {
            self.thread = created
            readySem.wait()
        } else {
            _ = Unmanaged<StartContext>.fromOpaque(ctxPtr).takeRetainedValue()
            _ = Unmanaged<PinnedSerialWorker>.fromOpaque(retainedSelf).takeRetainedValue()
        }
    }

    deinit {
        shutdown()
        pthread_cond_destroy(cond)
        pthread_mutex_destroy(mutex)
        cond.deallocate()
        mutex.deallocate()
    }

    /// Unique Mach/POSIX `pthread_threadid_np` of the persistent worker thread.
    public var pinnedThreadID: UInt64 {
        pthread_mutex_lock(mutex)
        let tid = workerThreadID
        pthread_mutex_unlock(mutex)
        return tid
    }

    /// Enqueues `work` onto the persistent pinned `pthread` in strict FIFO order.
    public func async(_ work: @escaping @Sendable () -> Void) {
        pthread_mutex_lock(mutex)
        if stopping || thread == nil {
            pthread_mutex_unlock(mutex)
            work()
            return
        }
        queue.append(work)
        pthread_cond_signal(cond)
        pthread_mutex_unlock(mutex)
    }

    /// Executes `body` synchronously on the persistent pinned `pthread` and returns its result
    /// (or rethrows its error) to the caller. Re-entrant calls already on the worker execute inline.
    public func sync<T>(_ body: () throws -> T) throws -> T {
        var currentTID: UInt64 = 0
        _ = pthread_threadid_np(nil, &currentTID)
        if currentTID != 0 && currentTID == pinnedThreadID {
            return try body()
        }
        return try withoutActuallyEscaping(body) { escapable in
            let box = SyncCallBox<T>(fn: escapable)
            self.async {
                box.execute()
            }
            return try box.waitResult()
        }
    }

    /// Drains queued work and joins the persistent `pthread` idempotently.
    public func shutdown() {
        pthread_mutex_lock(mutex)
        if joined {
            pthread_mutex_unlock(mutex)
            return
        }
        stopping = true
        let toJoin = thread
        joined = true
        pthread_cond_broadcast(cond)
        pthread_mutex_unlock(mutex)
        if let toJoin {
            _ = pthread_join(toJoin, nil)
        }
    }

    private func runLoop(ready: DispatchSemaphore) {
        _ = pthread_setname_np(label)
        AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: affinityTag)
        var tid: UInt64 = 0
        _ = pthread_threadid_np(nil, &tid)
        pthread_mutex_lock(mutex)
        workerThreadID = tid
        pthread_mutex_unlock(mutex)
        ready.signal()

        let spinBudgetNs = spinMicroseconds &* 1_000
        while true {
            var nextJob: (() -> Void)?
            pthread_mutex_lock(mutex)
            if head >= queue.count && !stopping && spinBudgetNs > 0 {
                pthread_mutex_unlock(mutex)
                let deadline = Self.nowNanoseconds() &+ spinBudgetNs
                var spinIter: UInt32 = 0
                while true {
                    pthread_mutex_lock(mutex)
                    if head < queue.count || stopping {
                        break
                    }
                    pthread_mutex_unlock(mutex)
                    for _ in 0..<8 {
                        pthread_yield_np()
                    }
                    spinIter &+= 1
                    if (spinIter & 7) == 0 && Self.nowNanoseconds() >= deadline {
                        pthread_mutex_lock(mutex)
                        break
                    }
                }
            }
            while head >= queue.count && !stopping {
                pthread_cond_wait(cond, mutex)
            }
            if head < queue.count {
                nextJob = queue[head]
                head += 1
                if head == queue.count {
                    queue.removeAll(keepingCapacity: true)
                    head = 0
                } else if head >= 32 && head * 2 >= queue.count {
                    queue.removeFirst(head)
                    head = 0
                }
            } else if stopping {
                pthread_mutex_unlock(mutex)
                break
            }
            pthread_mutex_unlock(mutex)
            if let job = nextJob {
                autoreleasepool {
                    job()
                }
            }
        }
    }
}

private final class SyncCallBox<T>: @unchecked Sendable {
    private var fn: (() throws -> T)?
    private let done = DispatchSemaphore(value: 0)
    private var outcome: Result<T, Error>?

    init(fn: @escaping () throws -> T) {
        self.fn = fn
    }

    func execute() {
        do {
            guard let body = fn else { return }
            fn = nil
            outcome = Result { try body() }
        }
        // `body` and `fn` are released BEFORE signaling `done`, so the caller never exits
        // `withoutActuallyEscaping` while the worker thread still holds a reference to the closure.
        done.signal()
    }

    func waitResult() throws -> T {
        done.wait()
        guard let outcome else {
            preconditionFailure("PinnedSerialWorker.sync completed without outcome")
        }
        return try outcome.get()
    }
}
