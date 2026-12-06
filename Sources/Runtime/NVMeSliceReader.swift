import Darwin
import Foundation
import Metal
import MetalBackend

public enum NVMeReaderError: Error, Equatable, Sendable {
    case openFailed(path: String, errno: Int32)
    case fcntlNoCacheFailed(errno: Int32)
    case shortRead(offset: UInt64, expected: Int, actual: Int)
    case metalIOFailed(String)
}

public struct MetalBufferReadRequest: @unchecked Sendable {
    public let fileOffset: Int
    public let byteCount: Int
    public let bufferOffset: Int

    public init(fileOffset: Int, byteCount: Int, bufferOffset: Int) {
        self.fileOffset = fileOffset
        self.byteCount = byteCount
        self.bufferOffset = bufferOffset
    }
}

public struct SliceReadRequest: @unchecked Sendable {
    public let fileOffset: UInt64
    public let byteCount: Int
    public let destination: UnsafeMutableRawPointer

    public init(fileOffset: UInt64, byteCount: Int, destination: UnsafeMutableRawPointer) {
        self.fileOffset = fileOffset
        self.byteCount = byteCount
        self.destination = destination
    }
}

/// 4-worker `F_NOCACHE` parallel NVMe slice streamer (Plan V3 M4-1).
/// Reads 16 KiB-aligned `544 KiB` / `816 KiB` expert slices directly into preallocated Metal buffers.
public final class NVMeSliceReader: @unchecked Sendable {
    private let fd: Int32
    private let workers: [DispatchQueue]
    private let prefetchWorkers: [DispatchQueue]
    private let cursorLock = NSLock()
    private var demandWorkerCursor: Int = 0
    private var prefetchWorkerCursor: Int = 0
    private var closed = false
    private let closeLock = NSLock()
    private let ioQueue: (any MTLIOCommandQueue)?
    private let ioHandle: (any MTLIOFileHandle)?

    public init(
        fileURL: URL,
        workerCount: Int = 4,
        useNoCache: Bool = false,
        metalDevice: (any MTLDevice)? = nil
    ) throws {
        precondition(workerCount >= 1 && workerCount <= 8)
        let descriptor = Darwin.open(fileURL.path, O_RDONLY)
        guard descriptor >= 0 else {
            throw NVMeReaderError.openFailed(path: fileURL.path, errno: errno)
        }
        if useNoCache {
            guard Darwin.fcntl(descriptor, F_NOCACHE, 1) == 0 else {
                let err = errno
                Darwin.close(descriptor)
                throw NVMeReaderError.fcntlNoCacheFailed(errno: err)
            }
        }
        self.fd = descriptor
        self.workers = (0..<workerCount).map {
            DispatchQueue(label: "ttdd.nvme.worker.\($0)", qos: .userInteractive)
        }
        let pfQoSName = ProcessInfo.processInfo.environment["TTDD_PREFETCH_QOS"] ?? "utility"
        let pfQoS: DispatchQoS = switch pfQoSName {
        case "userInteractive": .userInteractive
        case "userInitiated": .userInitiated
        case "default": .default
        default: .utility
        }
        let pfWorkerCount = min(8, max(1, Int(ProcessInfo.processInfo.environment["TTDD_PREFETCH_WORKERS"] ?? "\(workerCount)") ?? workerCount))
        self.prefetchWorkers = (0..<pfWorkerCount).map {
            DispatchQueue(label: "ttdd.nvme.prefetch.\($0)", qos: pfQoS)
        }
        if let device = metalDevice {
            let ioDesc = MTLIOCommandQueueDescriptor()
            ioDesc.type = .concurrent
            ioDesc.priority = .high
            if let q = try? device.makeIOCommandQueue(descriptor: ioDesc),
               let h = try? device.makeIOFileHandle(url: fileURL)
            {
                self.ioQueue = q
                self.ioHandle = h
            } else {
                self.ioQueue = nil
                self.ioHandle = nil
            }
        } else {
            self.ioQueue = nil
            self.ioHandle = nil
        }
    }

    public var supportsMetalIO: Bool {
        ioQueue != nil && ioHandle != nil
    }

    /// Streams slices directly from NVMe into a Metal buffer via Metal Fast Resource Loading (`MTLIOCommandQueue`).
    /// Requests are sorted by ascending fileOffset for optimal NVMe LBA coalescing.
    public func readIntoMetalBuffer(_ buffer: MTLBuffer, requests: [MetalBufferReadRequest]) throws {
        if requests.isEmpty { return }
        let sorted = requests.count > 1 ? requests.sorted { $0.fileOffset < $1.fileOffset } : requests
        guard let ioQueue, let ioHandle else {
            let ptr = buffer.contents()
            try readBatch(sorted.map {
                SliceReadRequest(
                    fileOffset: UInt64($0.fileOffset),
                    byteCount: $0.byteCount,
                    destination: ptr.advanced(by: $0.bufferOffset)
                )
            })
            return
        }
        try autoreleasepool {
            let cmd = ioQueue.makeCommandBuffer()
            for req in sorted {
                cmd.load(
                    buffer,
                    offset: req.bufferOffset,
                    size: req.byteCount,
                    sourceHandle: ioHandle,
                    sourceHandleOffset: req.fileOffset
                )
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.status != .complete {
                throw NVMeReaderError.metalIOFailed(cmd.error?.localizedDescription ?? "status=\(cmd.status.rawValue)")
            }
        }
    }

    /// Non-blocking Metal I/O: streams sorted slices directly from NVMe into `buffer` and signals `signalEvent`
    /// in hardware when complete, allowing the GPU compute command buffer to `encodeWaitForEvent` with zero CPU stall.
    public func readIntoMetalBufferAsync(
        _ buffer: MTLBuffer,
        requests: [MetalBufferReadRequest],
        signalEvent: any MTLSharedEvent,
        value: UInt64
    ) throws -> Bool {
        if requests.isEmpty { return false }
        let sorted = requests.count > 1 ? requests.sorted { $0.fileOffset < $1.fileOffset } : requests
        guard let ioQueue, let ioHandle else {
            try readIntoMetalBuffer(buffer, requests: sorted)
            return false
        }
        autoreleasepool {
            let cmd = ioQueue.makeCommandBuffer()
            for req in sorted {
                cmd.load(
                    buffer,
                    offset: req.bufferOffset,
                    size: req.byteCount,
                    sourceHandle: ioHandle,
                    sourceHandleOffset: req.fileOffset
                )
            }
            cmd.signalEvent(signalEvent, value: value)
            cmd.commit()
        }
        return true
    }

    deinit {
        close()
    }

    public func close() {
        closeLock.lock()
        defer { closeLock.unlock() }
        if !closed {
            Darwin.close(fd)
            closed = true
        }
    }

    /// Dispatches sorted `F_NOCACHE` `pread` requests non-blockingly across the 4 `.userInteractive`
    /// worker queues directly into Unified Memory (`expertSlab.contents()`), bypassing macOS's Unified
    /// Buffer Cache completely (`0` `File-backed pages`, `0` WKdm compressor thrash, `0` swapouts)
    /// while overlapping NVMe DMA with concurrent GPU compute.
    public func beginReadBatchAsync(_ requests: [SliceReadRequest], into handle: NVMeAsyncReadHandle) {
        if requests.isEmpty { return }
        let sorted = requests.count > 1 ? requests.sorted { $0.fileOffset < $1.fileOffset } : requests
        cursorLock.lock()
        let base = demandWorkerCursor
        demandWorkerCursor = (demandWorkerCursor &+ sorted.count) % workers.count
        cursorLock.unlock()
        for (index, req) in sorted.enumerated() {
            let queue = workers[(base + index) % workers.count]
            handle.group.enter()
            queue.async { [self] in
                do {
                    try self.readOne(req)
                } catch {
                    handle.record(error)
                }
                handle.group.leave()
            }
        }
    }

    /// Dispatches a speculative prefetch slice read onto the dedicated 4-lane `.userInitiated`
    /// prefetch worker pool (round-robin QD=4) so prefetches run in parallel across all 4 NVMe
    /// channels while NEVER head-of-line blocking `.userInteractive` demand misses.
    public func beginPrefetchSliceAsync(_ req: SliceReadRequest, into handle: NVMeAsyncReadHandle) {
        handle.enter()
        beginPrefetchSlicePreEnteredAsync(req, into: handle)
    }

    /// Dispatches a speculative prefetch slice read whose `handle.enter()` has ALREADY been recorded
    /// under `PrefetchStagingPool`'s lock (guaranteeing `handle.isCompleted == false` before publication).
    public func beginPrefetchSlicePreEnteredAsync(_ req: SliceReadRequest, into handle: NVMeAsyncReadHandle) {
        cursorLock.lock()
        let lane = prefetchWorkerCursor % prefetchWorkers.count
        prefetchWorkerCursor = (prefetchWorkerCursor &+ 1) % prefetchWorkers.count
        cursorLock.unlock()
        let queue = prefetchWorkers[lane]
        queue.async { [self] in
            if handle.tryBeginExecution() {
                do {
                    try self.readOne(req)
                } catch {
                    handle.record(error)
                }
            }
            handle.group.leave()
        }
    }

    /// Reads all requested slices in parallel across the `F_NOCACHE` worker pool.
    public func readBatch(_ requests: [SliceReadRequest]) throws {
        if requests.isEmpty { return }
        if requests.count == 1 {
            try readOne(requests[0])
            return
        }
        let sorted = requests.sorted { $0.fileOffset < $1.fileOffset }
        let grp = DispatchGroup()
        let lock = NSLock()
        let errBox = ReaderErrorBox()

        for (index, req) in sorted.enumerated() {
            let queue = workers[index % workers.count]
            grp.enter()
            queue.async { [self] in
                do {
                    try self.readOne(req)
                } catch {
                    lock.lock()
                    errBox.record(error)
                    lock.unlock()
                }
                grp.leave()
            }
        }
        grp.wait()
        try errBox.throwIfPresent()
    }

    private func readOne(_ req: SliceReadRequest) throws {
        var done = 0
        while done < req.byteCount {
            let n = Darwin.pread(
                fd,
                req.destination.advanced(by: done),
                req.byteCount - done,
                off_t(req.fileOffset) + off_t(done)
            )
            if n < 0 {
                if errno == EINTR { continue }
                throw NVMeReaderError.shortRead(offset: req.fileOffset, expected: req.byteCount, actual: done)
            }
            if n == 0 {
                throw NVMeReaderError.shortRead(offset: req.fileOffset, expected: req.byteCount, actual: done)
            }
            done += n
        }
    }
}

public final class NVMeAsyncReadHandle: @unchecked Sendable {
    fileprivate let group = DispatchGroup()
    private let lock = NSLock()
    private var firstError: Error?
    private var execState: Int32 = 0 // 0 = queued, 1 = started, 2 = cancelled

    public init() {}

    /// Marks one pending async I/O operation BEFORE publishing `NVMeAsyncReadHandle` to concurrent readers.
    public func enter() {
        group.enter()
    }

    public func tryBeginExecution() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if execState != 0 { return false }
        execState = 1
        return true
    }

    public func tryCancelBeforeStart() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if execState != 0 { return false }
        execState = 2
        return true
    }

    fileprivate func record(_ error: Error) {
        lock.lock()
        if firstError == nil { firstError = error }
        lock.unlock()
    }

    public var isCompleted: Bool {
        group.wait(timeout: .now()) == .success
    }

    public var hasError: Bool {
        lock.lock()
        let err = (execState == 2) || (firstError != nil)
        lock.unlock()
        return err
    }

    public func wait() throws {
        group.wait()
        lock.lock()
        let err = firstError
        let cancelled = (execState == 2)
        lock.unlock()
        if let err { throw err }
        if cancelled { throw NVMeReaderError.shortRead(offset: 0, expected: 1, actual: 0) }
    }
}

private final class ReaderErrorBox: @unchecked Sendable {
    private var first: Error?
    func record(_ error: Error) {
        if first == nil { first = error }
    }
    func throwIfPresent() throws {
        if let first { throw first }
    }
}
