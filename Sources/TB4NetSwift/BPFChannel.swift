import Darwin
import Foundation
import TB4NetSwiftC

private let bpfSetBufferLength = UInt(0xC0044266)
private let bpfSetInterface = UInt(0x8020426C)
private let bpfImmediate = UInt(0x80044270)
private let bpfHeaderComplete = UInt(0x80044275)
private let bpfSeeSent = UInt(0x80044277)
private let bpfSetFilter = UInt(0x80104267)

public enum BPFChannelError: Error {
    case invalidRecord
    case invalidFrame
    case openFailed(String, Int32)
    case ioctlFailed(String, Int32)
    case readFailed(Int32)
    case writeFailed(Int32)
    case timeout
    case closed
}

public enum BPFReceiveMode: Sendable {
    case exactPeer
    case anySourceToLocalOrBroadcast
}

public final class BPFChannel: @unchecked Sendable {
    private static let traceEnabled = ProcessInfo.processInfo.environment["TTDD_SWIFT_L2_TRACE"] == "1"
    private let descriptor: Int32
    private let localMAC: [UInt8]
    private let peerMAC: [UInt8]
    private let etherType: UInt16
    private let receiveMode: BPFReceiveMode
    private let lifetimeLock = NSCondition()
    private var closed = false
    private var closing = false
    private var activeOperations = 0
    private let receiveLock = NSLock()
    private var pendingFrames: ArraySlice<Data> = []

    init(
        descriptor: Int32,
        localMAC: [UInt8],
        peerMAC: [UInt8],
        etherType: UInt16,
        receiveMode: BPFReceiveMode = .exactPeer
    ) {
        self.descriptor = descriptor
        self.localMAC = localMAC
        self.peerMAC = peerMAC
        self.etherType = etherType
        self.receiveMode = receiveMode
    }

    static func openDescriptor(
        interface: String, attempt: (Int) -> (Int32, Int32)
    ) throws -> Int32 {
        var failure = ENOENT
        for index in 0..<256 {
            let (fd, code) = attempt(index)
            if fd >= 0 { return fd }
            if code == EACCES || failure == ENOENT || failure == EBUSY && code != ENOENT {
                failure = code
            }
        }
        throw BPFChannelError.openFailed(interface, failure)
    }

    static func validateWrite(_ written: Int, requested: Int) throws {
        // BPF can report the padded Ethernet frame size.
        guard written >= requested else { throw BPFChannelError.writeFailed(EIO) }
    }

    public static func open(
        interface: String,
        localMAC: [UInt8],
        peerMAC: [UInt8],
        etherType: UInt16 = 0x88B5,
        receiveMode: BPFReceiveMode = .exactPeer
    ) throws -> BPFChannel {
        guard localMAC.count == 6, peerMAC.count == 6 else { throw BPFChannelError.invalidFrame }
        try validateInterfaceName(interface)
        let descriptor = try openDescriptor(interface: interface) { index in
            "/dev/bpf\(index)".withCString { path in
                let fd = Darwin.open(path, O_RDWR)
                return (fd, fd < 0 ? errno : 0)
            }
        }

        do {
            var bufferLength = UInt32(512 * 1024)
            try ioctlRequired(descriptor, bpfSetBufferLength, &bufferLength, "bpfSetBufferLength")
            var request = try interfaceRequest(interface)
            try ioctlRequired(descriptor, bpfSetInterface, &request, "bpfSetInterface")
            var one = UInt32(1)
            var zero = UInt32(0)
            try ioctlRequired(descriptor, bpfImmediate, &one, "bpfImmediate")
            try ioctlRequired(descriptor, bpfHeaderComplete, &one, "bpfHeaderComplete")
            try ioctlRequired(descriptor, bpfSeeSent, &zero, "bpfSeeSent")
            var instructions = [
                bpf_insn(code: UInt16(BPF_LD | BPF_H | BPF_ABS), jt: 0, jf: 0, k: 12),
                bpf_insn(code: UInt16(BPF_JMP | BPF_JEQ | BPF_K), jt: 0, jf: 1, k: UInt32(etherType)),
                bpf_insn(code: UInt16(BPF_RET | BPF_K), jt: 0, jf: 0, k: UInt32.max),
                bpf_insn(code: UInt16(BPF_RET | BPF_K), jt: 0, jf: 0, k: 0)
            ]
            try instructions.withUnsafeMutableBufferPointer { buffer in
                var program = bpf_program()
                program.bf_len = 4
                guard let instructions = buffer.baseAddress else { throw BPFChannelError.invalidFrame }
                program.bf_insns = instructions
                try ioctlRequired(descriptor, bpfSetFilter, &program, "bpfSetFilter")
            }
            let flags = fcntl(descriptor, F_GETFL, 0)
            guard flags >= 0, fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) == 0 else {
                throw BPFChannelError.ioctlFailed("fcntl", errno)
            }
            return BPFChannel(
                descriptor: descriptor,
                localMAC: localMAC,
                peerMAC: peerMAC,
                etherType: etherType,
                receiveMode: receiveMode
            )
        } catch {
            Darwin.close(descriptor)
            throw error
        }
    }

    public func send(frame: Data, timeoutMilliseconds: UInt32 = 3000) throws {
        guard frame.count >= 46, frame.count <= 9014 else { throw BPFChannelError.invalidFrame }
        try beginOperation()
        defer { endOperation() }
        let deadline = Self.deadline(milliseconds: timeoutMilliseconds)
        try frame.withUnsafeBytes { raw in
            while true {
                if isClosed() { throw BPFChannelError.closed }
                let written = Darwin.write(descriptor, raw.baseAddress, raw.count)
                if written >= 0 {
                    try Self.validateWrite(written, requested: raw.count)
                    if Self.traceEnabled { print("SWIFT-BPF sent bytes=\(written)") }
                    return
                }
                let code = errno
                if code == EINTR { continue }
                if code != EAGAIN && code != EWOULDBLOCK {
                    throw BPFChannelError.writeFailed(code)
                }
                if Self.deadlineHasExpired(deadline: deadline, now: Self.nowMicroseconds()) {
                    throw BPFChannelError.timeout
                }
                sched_yield()
            }
        }
    }

    public func receive(timeoutMilliseconds: UInt32 = 3000) throws -> Data {
        let deadline = Self.deadline(milliseconds: timeoutMilliseconds)
        if !receiveLock.try() {
            let lockDeadline = Date(timeIntervalSinceNow: Double(timeoutMilliseconds) / 1000)
            guard receiveLock.lock(before: lockDeadline) else { throw BPFChannelError.timeout }
        }
        defer { receiveLock.unlock() }
        try beginOperation()
        defer { endOperation() }
        if let frame = pendingFrames.popFirst() { return frame }
        var buffer = [UInt8](repeating: 0, count: 512 * 1024)
        while true {
            if isClosed() { throw BPFChannelError.closed }
            let now = Self.nowMicroseconds()
            if Self.deadlineHasExpired(deadline: deadline, now: now) { throw BPFChannelError.timeout }
            var descriptor = pollfd(fd: self.descriptor, events: Int16(POLLIN), revents: 0)
            let remaining = Int(deadline - now)
            // Poll in short slices so a concurrent close is observed promptly
            // instead of waiting for the entire receive deadline.
            let sliceMilliseconds = min(max(remaining / 1000, 0), 50)
            let result = poll(&descriptor, 1, Int32(sliceMilliseconds))
            if result < 0 {
                if errno == EINTR { continue }
                throw BPFChannelError.readFailed(errno)
            }
            if result == 0 { continue }
            let count = buffer.withUnsafeMutableBytes { raw in
                Darwin.read(self.descriptor, raw.baseAddress, raw.count)
            }
            if count < 0 {
                if errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK { continue }
                throw BPFChannelError.readFailed(errno)
            }
            if Self.traceEnabled, count > 0 { print("SWIFT-BPF read bytes=\(count)") }
            let frames = try Self.parseRecords(Data(buffer.prefix(count)))
            pendingFrames =
                frames.filter {
                    Self.accepts(
                        frame: $0,
                        localMAC: localMAC,
                        peerMAC: peerMAC,
                        etherType: etherType,
                        receiveMode: receiveMode
                    )
                }[...]
            if let frame = pendingFrames.popFirst() { return frame }
        }
    }

    public func close() {
        lifetimeLock.lock()
        if closed {
            // Another thread is closing; wait until the descriptor is really
            // closed so every caller observes a completed close.
            while closing { lifetimeLock.wait() }
            lifetimeLock.unlock()
            return
        }
        closed = true
        closing = true
        while activeOperations > 0 { lifetimeLock.wait() }
        Darwin.close(descriptor)
        closing = false
        lifetimeLock.broadcast()
        lifetimeLock.unlock()
    }

    private func beginOperation() throws {
        lifetimeLock.lock()
        defer { lifetimeLock.unlock() }
        guard !closed else { throw BPFChannelError.closed }
        activeOperations += 1
    }

    private func endOperation() {
        lifetimeLock.lock()
        activeOperations -= 1
        if activeOperations == 0 { lifetimeLock.broadcast() }
        lifetimeLock.unlock()
    }

    private func isClosed() -> Bool {
        lifetimeLock.lock()
        defer { lifetimeLock.unlock() }
        return closed
    }

    public static func parseRecords(_ data: Data) throws -> [Data] {
        var frames: [Data] = []
        var offset = 0
        while offset < data.count {
            guard offset + MemoryLayout<bpf_hdr>.size <= data.count else {
                throw BPFChannelError.invalidRecord
            }
            let header = data.withUnsafeBytes { raw in
                raw.loadUnaligned(fromByteOffset: offset, as: bpf_hdr.self)
            }
            let headerLength = Int(header.bh_hdrlen)
            let capturedLength = Int(header.bh_caplen)
            let frameStart = offset + headerLength
            let frameEnd = frameStart + capturedLength
            guard headerLength > 0, frameStart >= offset, frameEnd <= data.count else {
                throw BPFChannelError.invalidRecord
            }
            frames.append(Data(data[frameStart..<frameEnd]))
            let recordLength = (headerLength + capturedLength + 3) & ~3
            guard recordLength > 0 else { throw BPFChannelError.invalidRecord }
            offset += recordLength
        }
        return frames
    }

    public static func accepts(
        frame: Data,
        localMAC: [UInt8],
        peerMAC: [UInt8],
        etherType: UInt16 = 0x88B5,
        receiveMode: BPFReceiveMode = .exactPeer
    ) -> Bool {
        guard localMAC.count == 6, peerMAC.count == 6, frame.count >= 46 else { return false }
        let bytes = [UInt8](frame)
        guard UInt16(bytes[12]) << 8 | UInt16(bytes[13]) == etherType else { return false }
        switch receiveMode {
        case .exactPeer:
            return Array(bytes[0..<6]) == localMAC && Array(bytes[6..<12]) == peerMAC
        case .anySourceToLocalOrBroadcast:
            let destination = Array(bytes[0..<6])
            let broadcast = [UInt8](repeating: 0xFF, count: 6)
            return destination == localMAC || destination == broadcast
        }
    }

    public static func deadlineHasExpired(deadline: UInt64, now: UInt64) -> Bool {
        now >= deadline
    }

    private static func deadline(milliseconds: UInt32) -> UInt64 {
        nowMicroseconds() + UInt64(milliseconds) * 1000
    }

    private static func nowMicroseconds() -> UInt64 {
        var value = timespec()
        clock_gettime(CLOCK_MONOTONIC, &value)
        return UInt64(value.tv_sec) * 1_000_000 + UInt64(value.tv_nsec) / 1000
    }

    static func validateInterfaceName(_ interface: String) throws {
        let bytes = Array(interface.utf8)
        guard !bytes.isEmpty else {
            throw BPFChannelError.ioctlFailed("bpfSetInterface", EINVAL)
        }
        guard !bytes.contains(0) else {
            throw BPFChannelError.ioctlFailed("bpfSetInterface", EINVAL)
        }
        guard bytes.count < Int(IFNAMSIZ) else {
            throw BPFChannelError.ioctlFailed("bpfSetInterface", ENAMETOOLONG)
        }
    }

    private static func interfaceRequest(_ interface: String) throws -> ifreq {
        try validateInterfaceName(interface)
        var request = ifreq()
        memset(&request, 0, MemoryLayout<ifreq>.size)
        let bytes = Array(interface.utf8)
        withUnsafeMutableBytes(of: &request) { raw in
            for index in 0..<bytes.count {
                raw[index] = bytes[index]
            }
        }
        return request
    }

    private static func ioctlRequired<T>(
        _ descriptor: Int32,
        _ request: UInt,
        _ value: inout T,
        _ name: String
    ) throws {
        let result = withUnsafeMutableBytes(of: &value) { raw in
            ttdd_bpf_ioctl(descriptor, request, raw.baseAddress)
        }
        guard result == 0 else {
            throw BPFChannelError.ioctlFailed(name, errno)
        }
    }
}
