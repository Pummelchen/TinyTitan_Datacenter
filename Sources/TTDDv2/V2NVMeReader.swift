import Darwin
import Foundation

/// High-throughput 2-FD `F_NOCACHE` + `F_RDAHEAD=0` LBA-sorted NVMe slice reader (`V2-M0.3`).
///
/// Uses `2` persistent `pthread` worker threads (`USER_INITIATED`, zero `libdispatch` thread-pool jitter)
/// sharing an LBA-sorted request batch even/odd across `fd0` and `fd1`.
public final class V2NVMeReader: @unchecked Sendable {
    public struct ReadRequest: @unchecked Sendable {
        public let fileOffset: UInt64
        public let destination: UnsafeMutableRawPointer
        public let byteCount: Int

        public init(
            fileOffset: UInt64,
            destination: UnsafeMutableRawPointer,
            byteCount: Int = Hobbit2D32Layout.sliceBytes
        ) {
            self.fileOffset = fileOffset
            self.destination = destination
            self.byteCount = byteCount
        }
    }

    public enum ReaderError: Error, CustomStringConvertible, Sendable {
        case openFailed(String, Int32)
        case fcntlFailed(String, Int32)
        case allocFailed(Int)
        case shortRead(offset: UInt64, expected: Int, actual: Int, errno: Int32)
        case threadSpawnFailed(Int32)

        public var description: String {
            switch self {
            case .openFailed(let p, let e): return "open(\(p)) failed errno=\(e)"
            case .fcntlFailed(let op, let e): return "fcntl(\(op)) failed errno=\(e)"
            case .allocFailed(let sz): return "posix_memalign(\(sz)) failed"
            case .shortRead(let off, let exp, let act, let e):
                return "pread(off=\(off), exp=\(exp)) returned \(act) errno=\(e)"
            case .threadSpawnFailed(let e): return "pthread_create failed errno=\(e)"
            }
        }
    }

    private final class WorkerContext: @unchecked Sendable {
        let workerIndex: Int
        let fd: Int32
        var mutex = pthread_mutex_t()
        var cond = pthread_cond_t()
        var hasWork = false
        var shouldStop = false
        var batch: [ReadRequest] = []
        var workerError: ReaderError? = nil

        init(workerIndex: Int, fd: Int32) {
            self.workerIndex = workerIndex
            self.fd = fd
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
    public let bounceBuffer0: UnsafeMutableRawPointer
    public let bounceBuffer1: UnsafeMutableRawPointer

    private let fd0: Int32
    private let fd1: Int32
    private let worker0: WorkerContext
    private let worker1: WorkerContext
    private var thread0: pthread_t?
    private var thread1: pthread_t?
    private let submitLock = NSLock()

    public init(fileURL: URL, bounceWindowSlices: Int = 32) throws {
        self.fileURL = fileURL
        self.bounceWindowSlices = max(2, bounceWindowSlices)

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

        let bounceBytes = self.bounceWindowSlices * Hobbit2D32Layout.sliceBytes
        var p0: UnsafeMutableRawPointer?
        var p1: UnsafeMutableRawPointer?
        if posix_memalign(&p0, V2Constants.pageSize, bounceBytes) != 0 || p0 == nil {
            close(d0); close(d1)
            throw ReaderError.allocFailed(bounceBytes)
        }
        if posix_memalign(&p1, V2Constants.pageSize, bounceBytes) != 0 || p1 == nil {
            free(p0)
            close(d0); close(d1)
            throw ReaderError.allocFailed(bounceBytes)
        }
        memset(p0!, 0, bounceBytes)
        memset(p1!, 0, bounceBytes)

        self.fd0 = d0
        self.fd1 = d1
        self.bounceBuffer0 = p0!
        self.bounceBuffer1 = p1!
        self.worker0 = WorkerContext(workerIndex: 0, fd: d0)
        self.worker1 = WorkerContext(workerIndex: 1, fd: d1)

        self.thread0 = try Self.spawnWorker(context: worker0)
        do {
            self.thread1 = try Self.spawnWorker(context: worker1)
        } catch {
            Self.stopWorker(context: worker0, thread: thread0)
            free(p0!); free(p1!)
            close(d0); close(d1)
            throw error
        }
    }

    deinit {
        Self.stopWorker(context: worker0, thread: thread0)
        Self.stopWorker(context: worker1, thread: thread1)
        free(bounceBuffer0)
        free(bounceBuffer1)
        close(fd0)
        close(fd1)
    }

    /// Sorts `requests` by ascending physical LBA offset (`fileOffset`), splits even/odd across the 2 persistent
    /// `F_NOCACHE` `pread` workers, and waits for completion.
    public func readBatchLBASorted(_ requests: [ReadRequest]) throws {
        guard !requests.isEmpty else { return }
        submitLock.lock()
        defer { submitLock.unlock() }

        let sorted = requests.sorted { $0.fileOffset < $1.fileOffset }
        var even: [ReadRequest] = []
        var odd: [ReadRequest] = []
        even.reserveCapacity((sorted.count + 1) / 2)
        odd.reserveCapacity(sorted.count / 2)
        for (i, req) in sorted.enumerated() {
            if (i & 1) == 0 {
                even.append(req)
            } else {
                odd.append(req)
            }
        }

        Self.dispatch(to: worker0, batch: even)
        Self.dispatch(to: worker1, batch: odd)

        let err0 = Self.waitIdle(context: worker0)
        let err1 = Self.waitIdle(context: worker1)
        if let err0 { throw err0 }
        if let err1 { throw err1 }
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

                    var firstErr: ReaderError? = nil
                    for req in jobs {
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
                        if firstErr != nil { break }
                    }

                    pthread_mutex_lock(&ctx.mutex)
                    ctx.workerError = firstErr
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

    private static func dispatch(to ctx: WorkerContext, batch: [ReadRequest]) {
        guard !batch.isEmpty else { return }
        pthread_mutex_lock(&ctx.mutex)
        ctx.batch = batch
        ctx.workerError = nil
        ctx.hasWork = true
        pthread_cond_signal(&ctx.cond)
        pthread_mutex_unlock(&ctx.mutex)
    }

    private static func waitIdle(context ctx: WorkerContext) -> ReaderError? {
        pthread_mutex_lock(&ctx.mutex)
        while ctx.hasWork {
            pthread_cond_wait(&ctx.cond, &ctx.mutex)
        }
        let err = ctx.workerError
        pthread_mutex_unlock(&ctx.mutex)
        return err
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
