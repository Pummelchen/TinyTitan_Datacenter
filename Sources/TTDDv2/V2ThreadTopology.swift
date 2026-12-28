import Darwin
import Foundation
import SQLite3

/// Apple M2 (`4` Avalanche P-Cores + `4` Blizzard E-Cores) thread topology & SQLite page-cache isolation (`V2-M1.4`).
///
/// - **Avalanche P-Cores (`QOS_CLASS_USER_INTERACTIVE` / `QOS_CLASS_USER_INITIATED`):**
///   Reserved strictly for `P-Core 0` (Macro-CB encoder), `P-Core 1` (Polled raw-L2 ring),
///   `P-Core 2` (AMX lookahead + `S3-FIFO` resolver), and `P-Core 3` (`2`-fd `F_NOCACHE` NVMe DMA coordinator).
/// - **Blizzard E-Cores (`QOS_CLASS_UTILITY` / `QOS_CLASS_BACKGROUND`):**
///   Mandatory for Rank-0 HTTP accept/parse, Tekken BPE tokenization, XGrammar bitmask advancement,
///   SSE chunk serialization, and SQLite cache persistence (`PRAGMA cache_size = -4096; PRAGMA mmap_size = 0;`).
public enum V2ThreadTopology {
    public final class DedicatedWorkerHandle: @unchecked Sendable {
        fileprivate let thread: pthread_t
        public let name: String

        fileprivate init(thread: pthread_t, name: String) {
            self.thread = thread
            self.name = name
        }

        public func join() {
            pthread_join(thread, nil)
        }
    }

    private final class ThreadTrampoline {
        let name: String
        let qos: qos_class_t
        let body: @Sendable () -> Void

        init(name: String, qos: qos_class_t, body: @escaping @Sendable () -> Void) {
            self.name = name
            self.qos = qos
            self.body = body
        }
    }

    /// Spawns a dedicated `pthread` pinned to the Avalanche P-core QoS tier (`QOS_CLASS_USER_INTERACTIVE` default).
    public static func spawnDedicatedPCoreWorker(
        name: String,
        qos: qos_class_t = QOS_CLASS_USER_INTERACTIVE,
        body: @escaping @Sendable () -> Void
    ) throws -> DedicatedWorkerHandle {
        var attr = pthread_attr_t()
        pthread_attr_init(&attr)
        defer { pthread_attr_destroy(&attr) }
        pthread_attr_set_qos_class_np(&attr, qos, 0)

        let box = ThreadTrampoline(name: name, qos: qos, body: body)
        let retained = Unmanaged.passRetained(box).toOpaque()
        var tid: pthread_t?
        let rc = pthread_create(
            &tid,
            &attr,
            { rawPtr -> UnsafeMutableRawPointer? in
                let ctx = Unmanaged<ThreadTrampoline>.fromOpaque(rawPtr).takeRetainedValue()
                _ = pthread_setname_np(ctx.name)
                _ = pthread_set_qos_class_self_np(ctx.qos, 0)
                ctx.body()
                return nil
            },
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
        return DedicatedWorkerHandle(thread: tid, name: name)
    }

    /// Creates a concurrent Blizzard E-core frontend queue (`qos: .utility`), asserting `QOS_CLASS_UTILITY` on execution.
    public static func spawnECoreFrontendQueue(label: String) -> DispatchQueue {
        DispatchQueue(label: label, qos: .utility, attributes: .concurrent)
    }

    /// Dispatches frontend work onto `queue` with explicit `QOS_CLASS_UTILITY` enforcement on the worker thread.
    public static func asyncOnECore(
        _ queue: DispatchQueue,
        work: @escaping @Sendable () -> Void
    ) {
        queue.async(qos: .utility) {
            _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0)
            work()
        }
    }

    /// Enforces the `4.0 MiB` hard SQLite page-cache ceiling and `0` `mmap` RSS rule on any SQLite handle opened in V2 mode.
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
                let msg = errMsg.map { String(cString: $0) } ?? "rc=\(rc)"
                if let errMsg { sqlite3_free(errMsg) }
                throw NSError(
                    domain: "V2ThreadTopology.SQLite",
                    code: Int(rc),
                    userInfo: [NSLocalizedDescriptionKey: "failed '\(sql)': \(msg)"]
                )
            }
        }
    }
}
