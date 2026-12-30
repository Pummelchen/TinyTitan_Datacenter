import Darwin
import Foundation
import SQLite3

/// Noncapturing C entry point for dedicated pthreads. The context is a single
/// retained reference consumed by `takeRetainedValue()` exactly once on start.
private func ttddV2PThreadTrampoline(_ rawPtr: UnsafeMutableRawPointer) -> UnsafeMutableRawPointer? {
    let ctx = Unmanaged<V2ThreadTopology.ThreadTrampoline>.fromOpaque(rawPtr).takeRetainedValue()
    _ = pthread_setname_np(ctx.name)
    if let error = V2ThreadTopology.pinCurrentThread(
        cluster: .performance,
        qos: ctx.qos,
        affinityTag: ctx.affinityTag
    ) {
        ctx.startupState.recordError(error)
        return nil
    }
    ctx.body()
    return nil
}

/// Apple M2 P/E-cluster thread topology and SQLite memory isolation (`V2-M1.4`).
/// QoS alone is not core affinity; these launchers also set Mach affinity tags and
/// the `kern.sched_thread_bind_cluster_type` cluster selector.
public enum V2ThreadTopology {
    public typealias ErrorHandler = @Sendable (String) -> Void
    public typealias CompletionHandler = @Sendable () -> Void

    fileprivate enum Cluster {
        case performance
        case efficiency
    }

    fileprivate final class WorkerStartupState: @unchecked Sendable {
        private let lock = NSLock()
        private var errorMessage: String?

        func recordError(_ message: String?) {
            lock.lock()
            errorMessage = message
            lock.unlock()
        }

        var error: String? {
            lock.lock()
            defer { lock.unlock() }
            return errorMessage
        }
    }

    public final class DedicatedWorkerHandle: @unchecked Sendable {
        fileprivate let thread: pthread_t
        public let name: String
        fileprivate let startupState: WorkerStartupState

        fileprivate init(thread: pthread_t, name: String, startupState: WorkerStartupState) {
            self.thread = thread
            self.name = name
            self.startupState = startupState
        }

        public var startupError: String? { startupState.error }

        public func join() {
            pthread_join(thread, nil)
        }
    }

    fileprivate final class ThreadTrampoline: @unchecked Sendable {
        let name: String
        let qos: qos_class_t
        let affinityTag: Int32
        let realtime: Bool
        let startupState: WorkerStartupState
        let body: @Sendable () -> Void

        init(
            name: String,
            qos: qos_class_t,
            affinityTag: Int32,
            realtime: Bool,
            startupState: WorkerStartupState,
            body: @escaping @Sendable () -> Void
        ) {
            self.name = name
            self.qos = qos
            self.affinityTag = affinityTag
            self.realtime = realtime
            self.startupState = startupState
            self.body = body
        }
    }

    /// Persistent P-cluster worker thread that executes serial one-shot work items without per-step `pthread_create` / `pthread_join` syscalls.
    public final class PersistentPCoreWorker: @unchecked Sendable {
        private var mutex = pthread_mutex_t()
        private var cond = pthread_cond_t()
        private var pendingWork: (@Sendable () -> Void)? = nil
        private var isRunningJob: Bool = false
        private var shouldShutdown: Bool = false
        private var workerHandle: DedicatedWorkerHandle? = nil

        public init(
            name: String,
            qos: qos_class_t = QOS_CLASS_USER_INTERACTIVE,
            affinityTag: Int32 = 2,
            realtime: Bool = false
        ) throws {
            pthread_mutex_init(&mutex, nil)
            pthread_cond_init(&cond, nil)
            self.workerHandle = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: name,
                qos: qos,
                affinityTag: affinityTag,
                realtime: realtime
            ) { [weak self] in
                self?.runLoop()
            }
        }

        deinit {
            shutdown()
            pthread_cond_destroy(&cond)
            pthread_mutex_destroy(&mutex)
        }

        private func runLoop() {
            while true {
                var job: (@Sendable () -> Void)? = nil
                pthread_mutex_lock(&mutex)
                while pendingWork == nil && !shouldShutdown {
                    pthread_cond_wait(&cond, &mutex)
                }
                if shouldShutdown && pendingWork == nil {
                    pthread_mutex_unlock(&mutex)
                    return
                }
                job = pendingWork
                pendingWork = nil
                pthread_mutex_unlock(&mutex)

                job?()

                pthread_mutex_lock(&mutex)
                isRunningJob = false
                pthread_cond_broadcast(&cond)
                pthread_mutex_unlock(&mutex)
            }
        }

        public func dispatch(_ work: @escaping @Sendable () -> Void) {
            pthread_mutex_lock(&mutex)
            while isRunningJob || pendingWork != nil {
                pthread_cond_wait(&cond, &mutex)
            }
            pendingWork = work
            isRunningJob = true
            pthread_cond_signal(&cond)
            pthread_mutex_unlock(&mutex)
        }

        /// Non-blocking opportunistic dispatch for speculative lookahead prefetch (`P-Core 3`):
        /// if the worker is still completing an earlier prefetch DMA, skips the stale lookahead
        /// in `< 50 ns` instead of stalling `P-Core 2`'s GPU `slotEvent` poller!
        @discardableResult
        public func tryDispatchIfIdle(_ work: @escaping @Sendable () -> Void) -> Bool {
            pthread_mutex_lock(&mutex)
            if isRunningJob || pendingWork != nil || shouldShutdown {
                pthread_mutex_unlock(&mutex)
                return false
            }
            pendingWork = work
            isRunningJob = true
            pthread_cond_signal(&cond)
            pthread_mutex_unlock(&mutex)
            return true
        }

        /// Non-blocking keep-latest dispatch: if the worker is busy, overwrite
        /// any pending job with the newest lookahead work instead of dropping it.
        @discardableResult
        public func tryDispatchKeepingLatest(_ work: @escaping @Sendable () -> Void) -> Bool {
            pthread_mutex_lock(&mutex)
            if shouldShutdown {
                pthread_mutex_unlock(&mutex)
                return false
            }
            if isRunningJob {
                pendingWork = work
                pthread_mutex_unlock(&mutex)
                return true
            }
            pendingWork = work
            isRunningJob = true
            pthread_cond_signal(&cond)
            pthread_mutex_unlock(&mutex)
            return true
        }

        public func waitUntilIdle() {
            pthread_mutex_lock(&mutex)
            while isRunningJob || pendingWork != nil {
                pthread_cond_wait(&cond, &mutex)
            }
            pthread_mutex_unlock(&mutex)
        }

        public func shutdown() {
            guard let handle = workerHandle else { return }
            pthread_mutex_lock(&mutex)
            shouldShutdown = true
            pthread_cond_broadcast(&cond)
            pthread_mutex_unlock(&mutex)
            handle.join()
            workerHandle = nil
        }
    }

    /// Spawns a dedicated P-cluster worker. Dedicated workers need unique tags;
    /// the two NVMe pread helpers are the documented exception and intentionally
    /// share P-Core 3 through the `V2NVMeReader` initializer (0 leaves the tag unset).
    public static func spawnDedicatedPCoreWorker(
        name: String,
        qos: qos_class_t = QOS_CLASS_USER_INTERACTIVE,
        affinityTag: Int32 = 1,
        realtime: Bool = false,
        body: @escaping @Sendable () -> Void
    ) throws -> DedicatedWorkerHandle {
        var attr = pthread_attr_t()
        guard pthread_attr_init(&attr) == 0 else {
            throw NSError(domain: "V2ThreadTopology", code: 1, userInfo: [NSLocalizedDescriptionKey: "pthread_attr_init failed"])
        }
        defer { pthread_attr_destroy(&attr) }
        let qosResult = pthread_attr_set_qos_class_np(&attr, qos, 0)
        guard qosResult == 0 else {
            throw NSError(
                domain: "V2ThreadTopology",
                code: Int(qosResult),
                userInfo: [NSLocalizedDescriptionKey: "pthread_attr_set_qos_class_np failed"]
            )
        }

        let startupState = WorkerStartupState()
        let box = ThreadTrampoline(
            name: name,
            qos: qos,
            affinityTag: affinityTag,
            realtime: realtime,
            startupState: startupState,
            body: body
        )
        let retained = Unmanaged.passRetained(box).toOpaque()
        // The C start routine consumes this retained reference with
        // takeRetainedValue(). If pthread_create fails, the failure path below
        // releases the same reference instead.
        let startRoutine: @convention(c) (UnsafeMutableRawPointer) -> UnsafeMutableRawPointer? =
            ttddV2PThreadTrampoline
        var tid: pthread_t?
        let rc = pthread_create(
            &tid,
            &attr,
            startRoutine,
            retained
        )
        guard rc == 0, let tid else {
            Unmanaged<ThreadTrampoline>.fromOpaque(retained).release()
            throw NSError(
                domain: "V2ThreadTopology",
                code: Int(rc),
                userInfo: [NSLocalizedDescriptionKey: "pthread_create(\(name)) failed rc=\(rc)"]
            )
        }
        return DedicatedWorkerHandle(thread: tid, name: name, startupState: startupState)
    }

    /// Creates a concurrent E-cluster frontend queue. Submit work through
    /// `asyncOnECore` with a distinct affinity tag for each concurrent worker.
    public static func spawnECoreFrontendQueue(label: String) -> DispatchQueue {
        DispatchQueue(label: label, qos: .utility, attributes: .concurrent)
    }

    /// Runs frontend work with E-cluster affinity and utility QoS. If the OS rejects
    /// either affinity operation, the work is not executed and `onError` is called.
    /// `onComplete` runs on both paths so semaphore/dispatch-group waiters cannot hang.
    public static func asyncOnECore(
        _ queue: DispatchQueue,
        affinityTag: Int32 = 1,
        onError: ErrorHandler? = nil,
        onComplete: CompletionHandler? = nil,
        work: @escaping @Sendable () -> Void
    ) {
        queue.async(qos: .utility) {
            defer { onComplete?() }
            if let error = pinCurrentThread(
                cluster: .efficiency,
                qos: QOS_CLASS_UTILITY,
                affinityTag: affinityTag
            ) {
                if let onError {
                    onError(error)
                } else {
                    NSLog("V2ThreadTopology: refusing unisolated frontend work: %@", error as NSString)
                }
                return
            }
            work()
        }
    }

    /// Reads the current thread's logical affinity tag (`pthread`-local storage backed by QoS + best-effort Mach hint)
    /// for qualification tests. `nil` means no tag was installed on this thread.
    public static func currentThreadAffinityTag() -> Int32? {
        guard let raw = pthread_getspecific(affinityTLSKey) else { return nil }
        return Int32(Int(bitPattern: raw))
    }

    private static let affinityTLSKey: pthread_key_t = {
        var key = pthread_key_t()
        _ = pthread_key_create(&key, nil)
        return key
    }()

    /// Public entry point for the V2 NVMe reader's persistent P-core workers.
    @discardableResult
    public static func pinCurrentThreadToPCoreForV2(
        affinityTag: Int32,
        qos: qos_class_t = QOS_CLASS_USER_INITIATED
    ) -> String? {
        pinCurrentThread(cluster: .performance, qos: qos, affinityTag: affinityTag)
    }

    @discardableResult
    fileprivate static func pinCurrentThread(
        cluster: Cluster,
        qos: qos_class_t,
        affinityTag: Int32,
        realtime: Bool = false
    ) -> String? {
        let qosResult = pthread_set_qos_class_self_np(qos, 0)
        // Best-effort Darwin cluster bind + Mach affinity hints: on Apple Silicon macOS 27,
        // `pthread_set_qos_class_self_np` (`QOS_CLASS_USER_INTERACTIVE` -> Avalanche P-cores,
        // `QOS_CLASS_UTILITY` -> Blizzard E-cores) is the authoritative kernel cluster selector,
        // while `kern.sched_thread_bind_cluster_type` (unprivileged `EPERM`) and `THREAD_AFFINITY_POLICY`
        // (`KERN_NOT_SUPPORTED = 46` on ARM64) are optional kernel hints matching `TB4NetMessageChannel.c`.
        let clusterByte: UInt8 = cluster == .performance ? UInt8(ascii: "P") : UInt8(ascii: "E")
        var clusterName = CChar(clusterByte)
        _ = sysctlbyname(
            "kern.sched_thread_bind_cluster_type",
            nil,
            nil,
            &clusterName,
            1
        )
        if realtime && cluster == .performance {
            var tb = mach_timebase_info_data_t()
            _ = mach_timebase_info(&tb)
            if tb.denom != 0 {
                let ticksPerUs = Double(tb.denom) / Double(tb.numer) * 1000.0
                var rt = thread_time_constraint_policy_data_t(
                    period: UInt32(1_000.0 * ticksPerUs),
                    computation: UInt32(900.0 * ticksPerUs),
                    constraint: UInt32(1_000.0 * ticksPerUs),
                    preemptible: 1
                )
                let rtCount = mach_msg_type_number_t(
                    MemoryLayout<thread_time_constraint_policy_data_t>.size / MemoryLayout<integer_t>.size
                )
                let rtPort = mach_thread_self()
                defer { mach_port_deallocate(mach_task_self_, rtPort) }
                _ = withUnsafeMutablePointer(to: &rt) { pointer in
                    pointer.withMemoryRebound(to: integer_t.self, capacity: Int(rtCount)) { ip in
                        thread_policy_set(rtPort, thread_policy_flavor_t(THREAD_TIME_CONSTRAINT_POLICY), ip, rtCount)
                    }
                }
                var prec = thread_precedence_policy_data_t(importance: 63)
                let precCount = mach_msg_type_number_t(
                    MemoryLayout<thread_precedence_policy_data_t>.size / MemoryLayout<integer_t>.size
                )
                _ = withUnsafeMutablePointer(to: &prec) { pointer in
                    pointer.withMemoryRebound(to: integer_t.self, capacity: Int(precCount)) { ip in
                        thread_policy_set(rtPort, thread_policy_flavor_t(THREAD_PRECEDENCE_POLICY), ip, precCount)
                    }
                }
            }
        }
        if affinityTag > 0 {
            if let bitPtr = UnsafeMutableRawPointer(bitPattern: Int(affinityTag)) {
                _ = pthread_setspecific(affinityTLSKey, bitPtr)
            }
            var policy = thread_affinity_policy_data_t(affinity_tag: affinityTag)
            let count = mach_msg_type_number_t(
                MemoryLayout<thread_affinity_policy_data_t>.size / MemoryLayout<integer_t>.size
            )
            let port = mach_thread_self()
            defer { mach_port_deallocate(mach_task_self_, port) }
            _ = withUnsafeMutablePointer(to: &policy) { pointer in
                pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { integerPointer in
                    thread_policy_set(
                        port,
                        thread_policy_flavor_t(THREAD_AFFINITY_POLICY),
                        integerPointer,
                        count
                    )
                }
            }
        } else {
            _ = pthread_setspecific(affinityTLSKey, nil)
        }
        guard qosResult == 0 else {
            return "cluster=\(cluster == .performance ? "P" : "E") qos=\(qosResult)"
        }
        return nil
    }

    /// Enforces SQLite's 4 MiB page-cache target and disables mmap/temp-RAM growth.
    /// This is a SQLite cache ceiling, not a claim of a hard process-wide RSS cap.
    public static func applyV2SQLiteMemoryCaps(db: OpaquePointer) throws {
        let pragmas = [
            "PRAGMA cache_size = -4096;",
            "PRAGMA mmap_size = 0;",
            "PRAGMA temp_store = FILE;"
        ]
        for sql in pragmas {
            var errMsg: UnsafeMutablePointer<CChar>? = nil
            let rc = sqlite3_exec(db, sql, nil, nil, &errMsg)
            if rc != SQLITE_OK {
                let message = errMsg.map { String(cString: $0) } ?? "rc=\(rc)"
                if let errMsg { sqlite3_free(errMsg) }
                throw NSError(
                    domain: "V2ThreadTopology.SQLite",
                    code: Int(rc),
                    userInfo: [NSLocalizedDescriptionKey: "failed '\(sql)': \(message)"]
                )
            }
        }
    }
}
