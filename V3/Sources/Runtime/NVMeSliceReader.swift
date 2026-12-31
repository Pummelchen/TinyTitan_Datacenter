import Compression
import Core
import Darwin
import Foundation
import Metal
import MetalBackend
import Synchronization

public enum NVMeReaderError: Error, Equatable, Sendable {
    case openFailed(path: String, errno: Int32)
    case statFailed(errno: Int32)
    case fcntlNoCacheFailed(errno: Int32)
    case shortRead(offset: UInt64, expected: Int, actual: Int)
    case lzmeshDecodeFailed(offset: UInt64, expected: Int, actual: Int)
    case metalIOFailed(String)
    case invalidRequest(String)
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
    public let lzmeshCompressedBytes: Int
    public let lzmeshRawOutputBytes: Int
    public let causalLayer: UInt8
    public let causalExpertID: UInt16
    public let causalFlags: UInt8
    /// Optional capacity of `destination`. When supplied, the reader verifies
    /// that the write (compressed or decompressed length) fits before issuing I/O.
    public let destinationCapacityBytes: Int?
    /// Optional L2 victim cache archive action executed on the NVMe worker thread right before
    /// `destination` is overwritten by `pread`, removing `816 KiB` `memcpy` stalls from the main thread.
    public let preOverwriteVictimCache: POSIXExpertVictimCache?
    public let preOverwriteVictimKey: ExpertKey
    public let preOverwriteVictimBytes: Int

    public init(
        fileOffset: UInt64,
        byteCount: Int,
        destination: UnsafeMutableRawPointer,
        lzmeshCompressedBytes: Int = 0,
        lzmeshRawOutputBytes: Int = 0,
        causalLayer: UInt8 = 0xFF,
        causalExpertID: UInt16 = 0,
        causalFlags: UInt8 = 0,
        destinationCapacityBytes: Int? = nil,
        preOverwriteVictimCache: POSIXExpertVictimCache? = nil,
        preOverwriteVictimKey: ExpertKey = ExpertKey(layer: 0, expert: 0),
        preOverwriteVictimBytes: Int = 0
    ) {
        self.fileOffset = fileOffset
        self.byteCount = byteCount
        self.destination = destination
        self.lzmeshCompressedBytes = lzmeshCompressedBytes
        self.lzmeshRawOutputBytes = lzmeshRawOutputBytes
        self.causalLayer = causalLayer
        self.causalExpertID = causalExpertID
        self.causalFlags = causalFlags
        self.destinationCapacityBytes = destinationCapacityBytes
        self.preOverwriteVictimCache = preOverwriteVictimCache
        self.preOverwriteVictimKey = preOverwriteVictimKey
        self.preOverwriteVictimBytes = preOverwriteVictimBytes
    }

    @inline(__always)
    public func archiveVictimBeforeOverwriteIfNeeded() {
        if let cache = preOverwriteVictimCache, preOverwriteVictimBytes > 0 {
            cache.insert(
                key: preOverwriteVictimKey,
                source: UnsafeRawPointer(destination),
                byteCount: preOverwriteVictimBytes
            )
        }
    }
}

/// 4-worker `F_NOCACHE` parallel NVMe slice streamer (Plan V3 M4-1).
/// Reads 16 KiB-aligned `544 KiB` / `816 KiB` expert slices directly into preallocated Metal buffers,
/// with optional Mode 2 2-stage decoupled `F_NOCACHE pread -> parallel Apple LZMESH (0xE05) decode`.
public final class NVMeSliceReader: @unchecked Sendable {
    private static let lzmeshAlgorithm = compression_algorithm(rawValue: 0xE05)
    private static let compStagingStride = 835_584
    private let fd: Int32
    private let fileSize: UInt64
    private let demandPriorityEnabled: Bool
    private let activeDemandReads = Atomic<Int32>(0)
    internal let workers: [DispatchQueue]
    private let prefetchWorkers: [DispatchQueue]
    private let decompWorkers: [DispatchQueue]
    private let decompScratches: [UnsafeMutableRawPointer]
    private let syncDecompLock = NSLock()
    private let syncDecompScratch: UnsafeMutableRawPointer?
    private let syncCompStage: UnsafeMutableRawPointer?
    private let compStagingBase: UnsafeMutableRawPointer?
    private let compStagingCount: Int
    private let compSem: DispatchSemaphore?
    private let compLock = NSLock()
    private var compFreeSlots: [Int] = []
    private let cursorLock = NSLock()
    private var demandWorkerCursor: Int = 0
    private var prefetchWorkerCursor: Int = 0
    private var decompWorkerCursor: Int = 0
    private let lifetimeCondition = NSCondition()
    private var activeFileOperations = 0
    private var closing = false
    private var closed = false
    private let ioQueue: (any MTLIOCommandQueue)?
    private let ioHandle: (any MTLIOFileHandle)?
    private final class PendingMetalIO: @unchecked Sendable {
        let commandBuffer: any MTLIOCommandBuffer
        private let condition = NSCondition()
        private var completed = false

        init(_ commandBuffer: any MTLIOCommandBuffer) {
            self.commandBuffer = commandBuffer
        }

        var isCompleted: Bool {
            condition.lock()
            defer { condition.unlock() }
            return completed
        }

        func markCompleted() {
            condition.lock()
            completed = true
            condition.broadcast()
            condition.unlock()
        }

        func waitUntilCompleted() {
            condition.lock()
            while !completed {
                condition.wait()
            }
            condition.unlock()
        }
    }
    private final class CompletionSignal: @unchecked Sendable {
        private let condition: NSCondition

        init(_ condition: NSCondition) {
            self.condition = condition
        }

        func broadcast() {
            condition.lock()
            condition.broadcast()
            condition.unlock()
        }
    }
    private var pendingMetalIO: [UInt64: PendingMetalIO] = [:]

    public init(
        fileURL: URL,
        workerCount: Int = 4,
        useNoCache: Bool = false,
        metalDevice: (any MTLDevice)? = nil,
        enableLZMESHDecompression: Bool = false,
        defaultPrefetchQoS: DispatchQoS? = nil,
        defaultDemandPriority: Bool = true
    ) throws {
        precondition(workerCount >= 1 && workerCount <= 8)
        let descriptor = Darwin.open(fileURL.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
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
        var fileStatus = stat()
        guard Darwin.fstat(descriptor, &fileStatus) == 0 else {
            let err = errno
            Darwin.close(descriptor)
            throw NVMeReaderError.statFailed(errno: err)
        }
        guard (fileStatus.st_mode & S_IFMT) == S_IFREG else {
            Darwin.close(descriptor)
            throw NVMeReaderError.invalidRequest("not a regular file: \(fileURL.path)")
        }
        guard fileStatus.st_size >= 0 else {
            Darwin.close(descriptor)
            throw NVMeReaderError.invalidRequest("negative file size")
        }
        self.fd = descriptor
        self.fileSize = UInt64(fileStatus.st_size)
        self.workers = (0..<workerCount).map {
            DispatchQueue(label: "ttdd.nvme.worker.\($0)", qos: .userInteractive)
        }
        if let envDemandPrio = ProcessInfo.processInfo.environment["TTDD_DEMAND_IO_PRIORITY"] {
            self.demandPriorityEnabled = envDemandPrio != "0"
        } else {
            self.demandPriorityEnabled = defaultDemandPriority
        }
        let pfQoS: DispatchQoS
        if let pfQoSName = ProcessInfo.processInfo.environment["TTDD_PREFETCH_QOS"] {
            pfQoS =
                switch pfQoSName {
                case "userInteractive": .userInteractive
                case "userInitiated": .userInitiated
                case "default": .default
                default: .utility
                }
        } else {
            pfQoS = defaultPrefetchQoS ?? .utility
        }
        let pfWorkerCount = min(
            8, max(1, Int(ProcessInfo.processInfo.environment["TTDD_PREFETCH_WORKERS"] ?? "\(workerCount)") ?? workerCount))
        self.prefetchWorkers = (0..<pfWorkerCount).map {
            DispatchQueue(label: "ttdd.nvme.prefetch.\($0)", qos: pfQoS)
        }
        if enableLZMESHDecompression {
            let stageSlots = max(8, min(32, Int(ProcessInfo.processInfo.environment["TTDD_LZMESH_STAGE_SLOTS"] ?? "12") ?? 12))
            let decompCount = max(1, min(8, Int(ProcessInfo.processInfo.environment["TTDD_LZMESH_WORKERS"] ?? "4") ?? 4))
            let scratchBytes = max(64, compression_decode_scratch_buffer_size(Self.lzmeshAlgorithm))
            self.compStagingCount = stageSlots
            self.compStagingBase = UnsafeMutableRawPointer.allocate(
                byteCount: stageSlots * Self.compStagingStride,
                alignment: 16_384
            )
            self.compSem = DispatchSemaphore(value: stageSlots)
            self.compFreeSlots = Array(0..<stageSlots)
            self.decompWorkers = (0..<decompCount).map {
                DispatchQueue(label: "ttdd.nvme.lzmesh.\($0)", qos: .userInitiated)
            }
            self.decompScratches = (0..<decompCount).map { _ in
                UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
            }
            self.syncDecompScratch = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
            self.syncCompStage = UnsafeMutableRawPointer.allocate(byteCount: Self.compStagingStride, alignment: 16_384)
        } else {
            self.compStagingCount = 0
            self.compStagingBase = nil
            self.compSem = nil
            self.decompWorkers = []
            self.decompScratches = []
            self.syncDecompScratch = nil
            self.syncCompStage = nil
        }
        if let device = metalDevice, !enableLZMESHDecompression {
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

    private func validateReadRange(offset: UInt64, byteCount: Int, requireWithinInitFileSize: Bool = false) throws {
        guard byteCount >= 0 else {
            throw NVMeReaderError.invalidRequest("negative byte count")
        }
        guard offset <= UInt64(Int64.max) else {
            throw NVMeReaderError.invalidRequest("file offset exceeds off_t")
        }
        let (end, overflow) = offset.addingReportingOverflow(UInt64(byteCount))
        guard !overflow, end <= UInt64(Int64.max) else {
            throw NVMeReaderError.invalidRequest("read range overflows off_t")
        }
        if requireWithinInitFileSize {
            let length = UInt64(byteCount)
            guard length <= fileSize, offset <= fileSize - length else {
                throw NVMeReaderError.invalidRequest("read range exceeds file size")
            }
        }
    }

    private func validate(_ req: SliceReadRequest) throws {
        try validateReadRange(offset: req.fileOffset, byteCount: req.byteCount)
        if let capacity = req.destinationCapacityBytes {
            guard capacity >= 0 else {
                throw NVMeReaderError.invalidRequest("negative destination capacity")
            }
            let required = req.lzmeshCompressedBytes > 0 ? req.lzmeshRawOutputBytes : req.byteCount
            guard required >= 0, required <= capacity else {
                throw NVMeReaderError.invalidRequest("destination capacity exceeded")
            }
        }
        guard req.lzmeshCompressedBytes >= 0, req.lzmeshRawOutputBytes >= 0 else {
            throw NVMeReaderError.invalidRequest("negative lzmesh length")
        }
        if req.lzmeshCompressedBytes > 0 || req.lzmeshRawOutputBytes > 0 {
            guard req.lzmeshCompressedBytes > 0, req.lzmeshRawOutputBytes > 0 else {
                throw NVMeReaderError.invalidRequest("incomplete lzmesh request")
            }
            guard compStagingBase != nil, syncCompStage != nil else {
                throw NVMeReaderError.invalidRequest("lzmesh request without decompression staging")
            }
            guard req.lzmeshCompressedBytes <= req.byteCount, req.byteCount <= Self.compStagingStride else {
                throw NVMeReaderError.invalidRequest("lzmesh staging stride exceeded")
            }
        }
    }

    private func validate(_ req: MetalBufferReadRequest, bufferLength: Int) throws {
        guard req.fileOffset >= 0, req.byteCount >= 0, req.bufferOffset >= 0 else {
            throw NVMeReaderError.invalidRequest("negative Metal I/O range")
        }
        guard bufferLength >= 0 else {
            throw NVMeReaderError.invalidRequest("negative destination buffer length")
        }
        try validateReadRange(offset: UInt64(req.fileOffset), byteCount: req.byteCount, requireWithinInitFileSize: true)
        guard req.byteCount <= bufferLength, req.bufferOffset <= bufferLength - req.byteCount else {
            throw NVMeReaderError.invalidRequest("Metal I/O destination capacity exceeded")
        }
    }

    private func beginFileOperation() throws {
        lifetimeCondition.lock()
        defer { lifetimeCondition.unlock() }
        if closing || closed {
            throw NVMeReaderError.invalidRequest("reader is closed")
        }
        activeFileOperations += 1
    }

    private func endFileOperation() {
        lifetimeCondition.lock()
        activeFileOperations -= 1
        if activeFileOperations == 0 {
            lifetimeCondition.broadcast()
        }
        lifetimeCondition.unlock()
    }

    /// Streams slices directly from NVMe into a Metal buffer via Metal Fast Resource Loading (`MTLIOCommandQueue`).
    /// Requests are sorted by ascending fileOffset for optimal NVMe LBA coalescing.
    public func readIntoMetalBuffer(_ buffer: MTLBuffer, requests: [MetalBufferReadRequest]) throws {
        if requests.isEmpty { return }
        for req in requests {
            try validate(req, bufferLength: buffer.length)
        }
        let sorted = requests.count > 1 ? requests.sorted { $0.fileOffset < $1.fileOffset } : requests
        guard let ioQueue, let ioHandle else {
            let ptr = buffer.contents()
            try readBatch(
                sorted.map {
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
        for req in requests {
            try validate(req, bufferLength: buffer.length)
        }
        let sorted = requests.count > 1 ? requests.sorted { $0.fileOffset < $1.fileOffset } : requests
        guard let ioQueue, let ioHandle else {
            try readIntoMetalBuffer(buffer, requests: sorted)
            return false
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
            cmd.signalEvent(signalEvent, value: value)
            let box = PendingMetalIO(cmd)
            lifetimeCondition.lock()
            if closing || closed {
                lifetimeCondition.unlock()
                throw NVMeReaderError.invalidRequest("reader is closed")
            }
            guard pendingMetalIO[value] == nil else {
                lifetimeCondition.unlock()
                throw NVMeReaderError.invalidRequest("duplicate Metal I/O event value")
            }
            pendingMetalIO[value] = box
            lifetimeCondition.unlock()
            let signal = CompletionSignal(lifetimeCondition)
            cmd.addCompletedHandler { _ in
                box.markCompleted()
                signal.broadcast()
            }
            cmd.commit()
        }
        return true
    }

    /// Waits for one async Metal I/O submission and surfaces its completion
    /// error before the caller hands the destination buffer to the GPU.
    public func waitForAsyncRead(value: UInt64) throws {
        lifetimeCondition.lock()
        guard let box = pendingMetalIO[value] else {
            lifetimeCondition.unlock()
            throw NVMeReaderError.invalidRequest("unknown Metal I/O event value")
        }
        lifetimeCondition.unlock()
        box.waitUntilCompleted()
        box.commandBuffer.waitUntilCompleted()
        let status = box.commandBuffer.status
        let error = box.commandBuffer.error
        lifetimeCondition.lock()
        pendingMetalIO.removeValue(forKey: value)
        lifetimeCondition.unlock()
        guard status == .complete, error == nil else {
            throw NVMeReaderError.metalIOFailed(
                error?.localizedDescription ?? "status=\(status.rawValue)"
            )
        }
    }

    deinit {
        close()
        compStagingBase?.deallocate()
        for ptr in decompScratches {
            ptr.deallocate()
        }
        syncDecompScratch?.deallocate()
        syncCompStage?.deallocate()
    }

    public func close() {
        lifetimeCondition.lock()
        if closed {
            lifetimeCondition.unlock()
            return
        }
        if closing {
            while !closed {
                lifetimeCondition.wait()
            }
            lifetimeCondition.unlock()
            return
        }
        closing = true
        while activeFileOperations > 0
            || pendingMetalIO.values.contains(where: { !$0.isCompleted })
        {
            lifetimeCondition.wait()
        }
        Darwin.close(fd)
        closed = true
        lifetimeCondition.broadcast()
        lifetimeCondition.unlock()
    }

    /// Dispatches sorted `F_NOCACHE` `pread` requests non-blockingly across the 4 `.userInteractive`
    /// worker queues directly into Unified Memory (`expertSlab.contents()`), bypassing macOS's Unified
    /// Buffer Cache completely (`0` `File-backed pages`, `0` WKdm compressor thrash, `0` swapouts)
    /// while overlapping NVMe DMA with concurrent GPU compute.
    public func beginSingleSliceAsync(_ req: SliceReadRequest, into handle: NVMeAsyncReadHandle) {
        do {
            try validate(req)
            try beginFileOperation()
        } catch {
            handle.record(error)
            return
        }
        cursorLock.lock()
        let lane = demandWorkerCursor % workers.count
        demandWorkerCursor = (demandWorkerCursor &+ 1) % workers.count
        cursorLock.unlock()
        let queue = workers[lane]
        let cp = CausalProfiler.shared
        let prof = cp.enabled && req.causalLayer != 0xFF
        let enqTok = prof ? cp.currentDecodeToken : 0
        if prof {
            cp.record(
                op: .nvmeQueueInsert,
                flags: CausalEventFlags.instant | req.causalFlags,
                layer: req.causalLayer,
                tokenPos: enqTok,
                auxID: UInt32(req.causalExpertID),
                cbID: UInt32(req.byteCount)
            )
        }
        handle.group.enter()
        activeDemandReads.wrappingAdd(1, ordering: .acquiringAndReleasing)
        queue.async { [self] in
            defer { self.endFileOperation() }
            defer { _ = activeDemandReads.wrappingSubtract(1, ordering: .acquiringAndReleasing) }
            req.archiveVictimBeforeOverwriteIfNeeded()
            if prof {
                cp.record(
                    op: .nvmeWorkerStart,
                    flags: CausalEventFlags.instant | req.causalFlags,
                    layer: req.causalLayer,
                    tokenPos: enqTok,
                    auxID: UInt32(req.causalExpertID),
                    cbID: UInt32(req.byteCount)
                )
            }
            if req.lzmeshCompressedBytes > 0, compStagingBase != nil {
                self.readAndDispatchLZMESHAsync(req, into: handle)
            } else {
                if prof {
                    cp.record(
                        op: .nvmePread,
                        flags: CausalEventFlags.start | req.causalFlags,
                        layer: req.causalLayer,
                        tokenPos: enqTok,
                        auxID: UInt32(req.causalExpertID),
                        cbID: UInt32(req.byteCount)
                    )
                }
                do {
                    try self.readOne(req)
                    if prof {
                        let ts = CausalProfiler.nowNanoseconds()
                        cp.record(
                            op: .nvmePread,
                            flags: CausalEventFlags.end | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount),
                            timestampNs: ts
                        )
                        cp.record(
                            op: .nvmeGPUUsable,
                            flags: CausalEventFlags.instant | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount),
                            timestampNs: ts
                        )
                    }
                } catch {
                    if prof {
                        cp.record(
                            op: .nvmeFallbackOrFail,
                            flags: CausalEventFlags.instant | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount)
                        )
                    }
                    handle.record(error)
                }
                handle.group.leave()
            }
        }
    }

    public func beginReadBatchAsync(_ requests: [SliceReadRequest], into handle: NVMeAsyncReadHandle) {
        if requests.isEmpty { return }
        let sorted = requests.count > 1 ? requests.sorted { $0.fileOffset < $1.fileOffset } : requests
        cursorLock.lock()
        let base = demandWorkerCursor
        demandWorkerCursor = (demandWorkerCursor &+ sorted.count) % workers.count
        cursorLock.unlock()
        for (index, req) in sorted.enumerated() {
            do {
                try validate(req)
                try beginFileOperation()
            } catch {
                handle.record(error)
                continue
            }
            let queue = workers[(base + index) % workers.count]
            let cp = CausalProfiler.shared
            let prof = cp.enabled && req.causalLayer != 0xFF
            let enqTok = prof ? cp.currentDecodeToken : 0
            if prof {
                cp.record(
                    op: .nvmeQueueInsert,
                    flags: CausalEventFlags.instant | req.causalFlags,
                    layer: req.causalLayer,
                    tokenPos: enqTok,
                    auxID: UInt32(req.causalExpertID),
                    cbID: UInt32(req.byteCount)
                )
            }
            handle.group.enter()
            activeDemandReads.wrappingAdd(1, ordering: .acquiringAndReleasing)
            queue.async { [self] in
                defer { self.endFileOperation() }
                defer { _ = activeDemandReads.wrappingSubtract(1, ordering: .acquiringAndReleasing) }
                req.archiveVictimBeforeOverwriteIfNeeded()
                if prof {
                    cp.record(
                        op: .nvmeWorkerStart,
                        flags: CausalEventFlags.instant | req.causalFlags,
                        layer: req.causalLayer,
                        tokenPos: enqTok,
                        auxID: UInt32(req.causalExpertID),
                        cbID: UInt32(req.byteCount)
                    )
                }
                if req.lzmeshCompressedBytes > 0, compStagingBase != nil {
                    self.readAndDispatchLZMESHAsync(req, into: handle)
                } else {
                    if prof {
                        cp.record(
                            op: .nvmePread,
                            flags: CausalEventFlags.start | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount)
                        )
                    }
                    do {
                        try self.readOne(req)
                        if prof {
                            let ts = CausalProfiler.nowNanoseconds()
                            cp.record(
                                op: .nvmePread,
                                flags: CausalEventFlags.end | req.causalFlags,
                                layer: req.causalLayer,
                                tokenPos: enqTok,
                                auxID: UInt32(req.causalExpertID),
                                cbID: UInt32(req.byteCount),
                                timestampNs: ts
                            )
                            cp.record(
                                op: .nvmeGPUUsable,
                                flags: CausalEventFlags.instant | req.causalFlags,
                                layer: req.causalLayer,
                                tokenPos: enqTok,
                                auxID: UInt32(req.causalExpertID),
                                cbID: UInt32(req.byteCount),
                                timestampNs: ts
                            )
                        }
                    } catch {
                        if prof {
                            cp.record(
                                op: .nvmeFallbackOrFail,
                                flags: CausalEventFlags.instant | req.causalFlags,
                                layer: req.causalLayer,
                                tokenPos: enqTok,
                                auxID: UInt32(req.causalExpertID),
                                cbID: UInt32(req.byteCount)
                            )
                        }
                        handle.record(error)
                    }
                    handle.group.leave()
                }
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
        do {
            try validate(req)
            try beginFileOperation()
        } catch {
            handle.record(error)
            handle.group.leave()
            return
        }
        let cp = CausalProfiler.shared
        let prof = cp.enabled && req.causalLayer != 0xFF
        let enqTok = prof ? cp.currentDecodeToken : 0
        if prof {
            cp.record(
                op: .nvmeQueueInsert,
                flags: CausalEventFlags.instant | req.causalFlags,
                layer: req.causalLayer,
                tokenPos: enqTok,
                auxID: UInt32(req.causalExpertID),
                cbID: UInt32(req.byteCount)
            )
        }
        cursorLock.lock()
        let lane = prefetchWorkerCursor % prefetchWorkers.count
        prefetchWorkerCursor = (prefetchWorkerCursor &+ 1) % prefetchWorkers.count
        cursorLock.unlock()
        let queue = prefetchWorkers[lane]
        queue.async { [self] in
            defer { self.endFileOperation() }
            req.archiveVictimBeforeOverwriteIfNeeded()
            if self.demandPriorityEnabled {
                var yielded = 0
                while activeDemandReads.load(ordering: .acquiring) > 0 && yielded < 60 {
                    if handle.isCancelledBeforeStart {
                        handle.group.leave()
                        return
                    }
                    Darwin.usleep(50)
                    yielded += 1
                }
            }
            if handle.tryBeginExecution() {
                if prof {
                    cp.record(
                        op: .nvmeWorkerStart,
                        flags: CausalEventFlags.instant | req.causalFlags,
                        layer: req.causalLayer,
                        tokenPos: enqTok,
                        auxID: UInt32(req.causalExpertID),
                        cbID: UInt32(req.byteCount)
                    )
                }
                if req.lzmeshCompressedBytes > 0, compStagingBase != nil {
                    self.readAndDispatchLZMESHAsync(req, into: handle)
                    return
                }
                if prof {
                    cp.record(
                        op: .nvmePread,
                        flags: CausalEventFlags.start | req.causalFlags,
                        layer: req.causalLayer,
                        tokenPos: enqTok,
                        auxID: UInt32(req.causalExpertID),
                        cbID: UInt32(req.byteCount)
                    )
                }
                do {
                    try self.readOne(req)
                    if prof {
                        let ts = CausalProfiler.nowNanoseconds()
                        cp.record(
                            op: .nvmePread,
                            flags: CausalEventFlags.end | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount),
                            timestampNs: ts
                        )
                        cp.record(
                            op: .nvmeGPUUsable,
                            flags: CausalEventFlags.instant | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount),
                            timestampNs: ts
                        )
                    }
                } catch {
                    if prof {
                        cp.record(
                            op: .nvmeFallbackOrFail,
                            flags: CausalEventFlags.instant | req.causalFlags,
                            layer: req.causalLayer,
                            tokenPos: enqTok,
                            auxID: UInt32(req.causalExpertID),
                            cbID: UInt32(req.byteCount)
                        )
                    }
                    handle.record(error)
                }
            }
            handle.group.leave()
        }
    }

    /// Reads all requested slices in parallel across the `F_NOCACHE` worker pool.
    /// When `lzmeshCompressedBytes > 0` and `requests.count >= 2`, automatically uses the Mode 2
    /// 2-stage decoupled `NVMe pread(b+1) || CPU LZMESH decode(b)` pipeline!
    public func readBatch(_ requests: [SliceReadRequest]) throws {
        if requests.isEmpty { return }
        for req in requests {
            try validate(req)
        }
        try beginFileOperation()
        defer { endFileOperation() }
        if requests.count == 1 {
            activeDemandReads.wrappingAdd(1, ordering: .acquiringAndReleasing)
            defer { _ = activeDemandReads.wrappingSubtract(1, ordering: .acquiringAndReleasing) }
            try readOne(requests[0])
            return
        }
        if requests[0].lzmeshCompressedBytes > 0, compStagingBase != nil {
            let handle = NVMeAsyncReadHandle()
            beginReadBatchAsync(requests, into: handle)
            try handle.wait()
            return
        }
        activeDemandReads.wrappingAdd(Int32(requests.count), ordering: .acquiringAndReleasing)
        defer { _ = activeDemandReads.wrappingSubtract(Int32(requests.count), ordering: .acquiringAndReleasing) }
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

    /// Stage 1 -> Stage 2 pipelined LZMESH read:
    /// 1) Acquires a 16 KiB-aligned compressed staging slot and runs `F_NOCACHE pread` on the I/O worker.
    /// 2) Immediately dispatches `compression_decode_buffer(..., 0xE05)` onto `decompWorkers` and returns
    ///    so the I/O worker immediately begins `pread` of the next slice (`Read(b+1) || Decompress(b)`).
    private func readAndDispatchLZMESHAsync(_ req: SliceReadRequest, into handle: NVMeAsyncReadHandle) {
        guard let compSem, let stageBase = compStagingBase, !decompWorkers.isEmpty else {
            do {
                try readOne(req)
            } catch {
                handle.record(error)
            }
            handle.group.leave()
            return
        }
        compSem.wait()
        compLock.lock()
        let stageSlot = compFreeSlots.removeLast()
        compLock.unlock()
        let stagePtr = stageBase.advanced(by: stageSlot * Self.compStagingStride)

        do {
            try preadRaw(offset: req.fileOffset, byteCount: req.byteCount, into: stagePtr)
        } catch {
            compLock.lock()
            compFreeSlots.append(stageSlot)
            compLock.unlock()
            compSem.signal()
            handle.record(error)
            handle.group.leave()
            return
        }

        cursorLock.lock()
        let dLane = decompWorkerCursor % decompWorkers.count
        decompWorkerCursor = (decompWorkerCursor &+ 1) % decompWorkers.count
        cursorLock.unlock()

        decompWorkers[dLane].async { [self] in
            // The queue retains the reader and owns this staging slot until release.
            defer {
                self.compLock.lock()
                self.compFreeSlots.append(stageSlot)
                self.compLock.unlock()
                compSem.signal()
                handle.group.leave()
            }
            guard let base = self.compStagingBase else {
                handle.record(
                    NVMeReaderError.lzmeshDecodeFailed(
                        offset: req.fileOffset, expected: req.lzmeshRawOutputBytes, actual: 0
                    ))
                return
            }
            let slotPtr = base.advanced(by: stageSlot * Self.compStagingStride)
            let scratch = self.decompScratches[dLane]
            let decoded = compression_decode_buffer(
                req.destination.assumingMemoryBound(to: UInt8.self),
                req.lzmeshRawOutputBytes,
                UnsafeRawPointer(slotPtr).assumingMemoryBound(to: UInt8.self),
                req.lzmeshCompressedBytes,
                scratch,
                Self.lzmeshAlgorithm
            )
            if decoded != req.lzmeshRawOutputBytes {
                handle.record(
                    NVMeReaderError.lzmeshDecodeFailed(
                        offset: req.fileOffset,
                        expected: req.lzmeshRawOutputBytes,
                        actual: decoded
                    ))
            }
        }
    }

    private func preadRaw(offset: UInt64, byteCount: Int, into dst: UnsafeMutableRawPointer) throws {
        try validateReadRange(offset: offset, byteCount: byteCount)
        guard offset <= UInt64(Int64.max) else {
            throw NVMeReaderError.invalidRequest("file offset exceeds off_t")
        }
        let base = off_t(offset)
        var done = 0
        while done < byteCount {
            let (position, overflow) = base.addingReportingOverflow(off_t(done))
            guard !overflow, position >= base else {
                throw NVMeReaderError.invalidRequest("off_t overflow")
            }
            let n = Darwin.pread(
                fd,
                dst.advanced(by: done),
                byteCount - done,
                position
            )
            if n < 0 {
                if errno == EINTR { continue }
                throw NVMeReaderError.shortRead(offset: offset, expected: byteCount, actual: done)
            }
            if n == 0 {
                throw NVMeReaderError.shortRead(offset: offset, expected: byteCount, actual: done)
            }
            done += n
        }
    }

    private func readOne(_ req: SliceReadRequest) throws {
        try validate(req)
        if req.lzmeshCompressedBytes > 0,
            let syncStage = syncCompStage,
            let syncScratch = syncDecompScratch
        {
            syncDecompLock.lock()
            defer { syncDecompLock.unlock() }
            try preadRaw(offset: req.fileOffset, byteCount: req.byteCount, into: syncStage)
            let decoded = compression_decode_buffer(
                req.destination.assumingMemoryBound(to: UInt8.self),
                req.lzmeshRawOutputBytes,
                UnsafeRawPointer(syncStage).assumingMemoryBound(to: UInt8.self),
                req.lzmeshCompressedBytes,
                syncScratch,
                Self.lzmeshAlgorithm
            )
            guard decoded == req.lzmeshRawOutputBytes else {
                throw NVMeReaderError.lzmeshDecodeFailed(
                    offset: req.fileOffset,
                    expected: req.lzmeshRawOutputBytes,
                    actual: decoded
                )
            }
            return
        }
        try preadRaw(offset: req.fileOffset, byteCount: req.byteCount, into: req.destination)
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

    public var isCancelledBeforeStart: Bool {
        lock.lock()
        let c = execState == 2
        lock.unlock()
        return c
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
