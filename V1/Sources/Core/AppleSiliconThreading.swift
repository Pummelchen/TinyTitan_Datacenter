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

    @inline(__always)
    private static func saturatingSpinNanoseconds(_ microseconds: UInt64) -> UInt64 {
        let (product, overflow) = microseconds.multipliedReportingOverflow(by: 1_000)
        return overflow ? UInt64.max : product
    }

    /// Reference-counted kernel state shared between `PinnedSerialWorker` and its spawned `pthread`
    /// so `mutex` and `cond` remain valid until the `runLoop` exits — even if the last reference to
    /// `PinnedSerialWorker` is dropped from a closure executing on the worker's own `pthread`.
    private final class WorkerState: @unchecked Sendable {
        let label: String
        let affinityTag: Int32
        let spinMicroseconds: UInt64
        let mutex: UnsafeMutablePointer<pthread_mutex_t>
        let cond: UnsafeMutablePointer<pthread_cond_t>
        var thread: pthread_t?
        var queue: [() -> Void] = []
        var head: Int = 0
        var stopping = false
        var joined = false
        var detached = false
        var workerThreadID: UInt64 = 0

        init(label: String, affinityTag: Int32, spinMicroseconds: UInt64) {
            self.label = label
            self.affinityTag = affinityTag
            self.spinMicroseconds = spinMicroseconds
            self.mutex = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
            self.cond = UnsafeMutablePointer<pthread_cond_t>.allocate(capacity: 1)
            pthread_mutex_init(self.mutex, nil)
            pthread_cond_init(self.cond, nil)
            self.queue.reserveCapacity(16)
        }

        deinit {
            pthread_cond_destroy(cond)
            pthread_mutex_destroy(mutex)
            cond.deallocate()
            mutex.deallocate()
        }

        func runLoop(ready: DispatchSemaphore) {
            _ = pthread_setname_np(label)
            AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: affinityTag)
            var tid: UInt64 = 0
            _ = pthread_threadid_np(nil, &tid)
            pthread_mutex_lock(mutex)
            workerThreadID = tid
            let earlyStop = stopping
            pthread_mutex_unlock(mutex)
            ready.signal()
            if earlyStop { return }

            let spinBudgetNs = PinnedSerialWorker.saturatingSpinNanoseconds(spinMicroseconds)
            while true {
                var nextJob: (() -> Void)?
                pthread_mutex_lock(mutex)
                if head >= queue.count && !stopping && spinBudgetNs > 0 {
                    pthread_mutex_unlock(mutex)
                    let nowNs = PinnedSerialWorker.nowNanoseconds()
                    let (rawDeadline, overflow) = nowNs.addingReportingOverflow(spinBudgetNs)
                    let deadline = overflow ? UInt64.max : rawDeadline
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
                        if (spinIter & 7) == 0 && PinnedSerialWorker.nowNanoseconds() >= deadline {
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

    public enum FallbackPolicy: Sendable {
        /// Execute inline on the caller's thread if the worker is stopped or unavailable (default).
        case executeInline
        /// Drop the work closure without executing it if the worker is stopped or unavailable.
        case dropWhenStopped
    }

    public let label: String
    public let affinityTag: Int32
    public let spinMicroseconds: UInt64
    public let fallbackPolicy: FallbackPolicy
    private let state: WorkerState

    public init(
        label: String,
        affinityTag: Int32,
        spinMicroseconds: UInt64 = 0,
        readyTimeoutSeconds: Double = 5.0,
        fallbackPolicy: FallbackPolicy = .executeInline
    ) {
        self.label = label
        self.affinityTag = affinityTag
        self.spinMicroseconds = spinMicroseconds
        self.fallbackPolicy = fallbackPolicy
        let workerState = WorkerState(
            label: label,
            affinityTag: affinityTag,
            spinMicroseconds: spinMicroseconds
        )
        self.state = workerState

        let readySem = DispatchSemaphore(value: 0)
        var attr = pthread_attr_t()
        pthread_attr_init(&attr)
        _ = pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0)

        final class StartContext: @unchecked Sendable {
            let state: WorkerState
            let ready: DispatchSemaphore
            init(state: WorkerState, ready: DispatchSemaphore) {
                self.state = state
                self.ready = ready
            }
        }
        let ctxPtr = Unmanaged.passRetained(StartContext(state: workerState, ready: readySem)).toOpaque()
        var created: pthread_t?
        let rc = pthread_create(
            &created,
            &attr,
            { rawCtx -> UnsafeMutableRawPointer? in
                let startCtx = Unmanaged<StartContext>.fromOpaque(rawCtx).takeRetainedValue()
                startCtx.state.runLoop(ready: startCtx.ready)
                return nil
            },
            ctxPtr
        )
        pthread_attr_destroy(&attr)
        if rc == 0, let created {
            pthread_mutex_lock(workerState.mutex)
            workerState.thread = created
            pthread_mutex_unlock(workerState.mutex)
            let boundedTimeout = max(0.05, readyTimeoutSeconds)
            if readySem.wait(timeout: .now() + boundedTimeout) == .timedOut {
                // Fail safe without hanging init forever: mark stopping and detach the late thread.
                pthread_mutex_lock(workerState.mutex)
                workerState.stopping = true
                if !workerState.joined && !workerState.detached {
                    workerState.detached = true
                    workerState.thread = nil
                    _ = pthread_detach(created)
                }
                pthread_cond_broadcast(workerState.cond)
                pthread_mutex_unlock(workerState.mutex)
            }
        } else {
            _ = Unmanaged<StartContext>.fromOpaque(ctxPtr).takeRetainedValue()
        }
    }

    deinit {
        shutdown()
    }

    /// True when the persistent `pthread` is live and accepting queued work.
    public var isRunning: Bool {
        pthread_mutex_lock(state.mutex)
        let active = !state.stopping && state.thread != nil
        pthread_mutex_unlock(state.mutex)
        return active
    }

    /// Unique Mach/POSIX `pthread_threadid_np` of the persistent worker thread.
    public var pinnedThreadID: UInt64 {
        pthread_mutex_lock(state.mutex)
        let tid = state.workerThreadID
        pthread_mutex_unlock(state.mutex)
        return tid
    }

    /// Enqueues `work` onto the persistent pinned `pthread` in strict FIFO order.
    /// Returns `true` if queued onto the worker thread, or `false` if handled by `fallbackPolicy`.
    @discardableResult
    public func async(_ work: @escaping @Sendable () -> Void) -> Bool {
        pthread_mutex_lock(state.mutex)
        if state.stopping || state.thread == nil {
            pthread_mutex_unlock(state.mutex)
            if fallbackPolicy == .executeInline {
                work()
            }
            return false
        }
        state.queue.append(work)
        pthread_cond_signal(state.cond)
        pthread_mutex_unlock(state.mutex)
        return true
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
            let queued = self.async {
                box.execute()
            }
            if !queued && fallbackPolicy == .dropWhenStopped {
                box.execute()
            }
            return try box.waitResult()
        }
    }

    /// Drains queued work and joins (or safely detaches if invoked from the worker thread itself)
    /// the persistent `pthread` idempotently.
    public func shutdown() {
        var currentTID: UInt64 = 0
        _ = pthread_threadid_np(nil, &currentTID)

        pthread_mutex_lock(state.mutex)
        state.stopping = true
        pthread_cond_broadcast(state.cond)

        if state.joined || state.detached {
            pthread_mutex_unlock(state.mutex)
            return
        }
        guard let toJoin = state.thread else {
            state.joined = true
            pthread_mutex_unlock(state.mutex)
            return
        }
        let isSelfThread = (currentTID != 0 && currentTID == state.workerThreadID)
            || pthread_equal(pthread_self(), toJoin) != 0
        if isSelfThread {
            state.detached = true
            state.thread = nil
            pthread_mutex_unlock(state.mutex)
            _ = pthread_detach(toJoin)
            return
        }
        state.joined = true
        state.thread = nil
        pthread_mutex_unlock(state.mutex)

        let rc = pthread_join(toJoin, nil)
        if rc == EDEADLK {
            _ = pthread_detach(toJoin)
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
