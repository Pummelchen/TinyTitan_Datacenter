import Darwin
import Foundation
import Core

public protocol FrameChannel: AnyObject, Sendable {
    func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws
    func recvFrame(
        expectedType: WireMessageType,
        expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64,
        expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer,
        expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader
    func close()
}

/// Low-level POSIX TCP socket tuned for direct Thunderbolt 4 links (Plan V3 M1-2).
public final class DirectSocket: FrameChannel, @unchecked Sendable {
    public let fd: Int32
    private var isClosed = false
    private let closeLock = NSLock()

    public init(fd: Int32, timeoutSeconds: Int = 10) {
        self.fd = fd
        Self.configure(fd: fd, timeoutSeconds: timeoutSeconds)
    }

    deinit {
        close()
    }

    public func close() {
        closeLock.lock()
        defer { closeLock.unlock() }
        if !isClosed {
            Darwin.close(fd)
            isClosed = true
        }
    }

    public static func configure(fd: Int32, timeoutSeconds: Int = 10) {
        var one: Int32 = 1
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        var bufSize: Int32 = 4 * 1024 * 1024
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufSize, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufSize, socklen_t(MemoryLayout<Int32>.size))
        var tv = timeval(tv_sec: timeoutSeconds, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
    }

    public static func listenAndAccept(
        bindIP: String,
        port: UInt16,
        timeoutSeconds: Int = 10
    ) throws -> DirectSocket {
        let lfd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard lfd >= 0 else { throw TransportError.socketCreationFailed(errno) }
        defer { Darwin.close(lfd) }

        var one: Int32 = 1
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        inet_pton(AF_INET, bindIP, &addr.sin_addr)

        let bres = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(lfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bres == 0 else { throw TransportError.bindFailed(ip: bindIP, port: port, errno: errno) }
        guard Darwin.listen(lfd, 4) == 0 else { throw TransportError.listenFailed(errno) }

        let cfd = Darwin.accept(lfd, nil, nil)
        guard cfd >= 0 else { throw TransportError.acceptFailed(errno) }
        return DirectSocket(fd: cfd, timeoutSeconds: timeoutSeconds)
    }

    public static func connect(
        remoteIP: String,
        port: UInt16,
        maxRetries: Int = 200,
        retryDelayUs: UInt32 = 10_000,
        timeoutSeconds: Int = 10
    ) throws -> DirectSocket {
        var lastErrno: Int32 = 0
        for _ in 0..<maxRetries {
            let sfd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard sfd >= 0 else { throw TransportError.socketCreationFailed(errno) }
            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = port.bigEndian
            inet_pton(AF_INET, remoteIP, &addr.sin_addr)
            let res = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.connect(sfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            if res == 0 {
                return DirectSocket(fd: sfd, timeoutSeconds: timeoutSeconds)
            }
            lastErrno = errno
            Darwin.close(sfd)
            usleep(retryDelayUs)
        }
        throw TransportError.connectFailed(ip: remoteIP, port: port, errno: lastErrno)
    }

    @inline(__always)
    public func sendAll(_ ptr: UnsafeRawPointer, count: Int) throws {
        var offset = 0
        while offset < count {
            let n = Darwin.send(fd, ptr.advanced(by: offset), count - offset, 0)
            if n < 0 {
                if errno == EINTR { continue }
                throw TransportError.ioFailed(operation: "send", errno: errno)
            }
            if n == 0 { throw TransportError.peerClosed }
            offset += n
        }
    }

    @inline(__always)
    public func recvAll(_ ptr: UnsafeMutableRawPointer, count: Int) throws {
        var offset = 0
        while offset < count {
            let n = Darwin.recv(fd, ptr.advanced(by: offset), count - offset, 0)
            if n < 0 {
                if errno == EINTR { continue }
                throw TransportError.ioFailed(operation: "recv", errno: errno)
            }
            if n == 0 { throw TransportError.peerClosed }
            offset += n
        }
    }

    public func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {
        var hdrBuf = [UInt8](repeating: 0, count: WireFrameHeader.byteCount)
        hdrBuf.withUnsafeMutableBytes { raw in
            header.encode(into: raw.baseAddress!)
        }
        try hdrBuf.withUnsafeBytes { raw in
            try sendAll(raw.baseAddress!, count: WireFrameHeader.byteCount)
        }
        if header.payloadLength > 0, let payload {
            try sendAll(payload, count: Int(header.payloadLength))
        }
    }

    public func recvFrame(
        expectedType: WireMessageType,
        expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64,
        expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer,
        expectedSenderRank: UInt8? = nil
    ) throws -> WireFrameHeader {
        var hdrBuf = [UInt8](repeating: 0, count: WireFrameHeader.byteCount)
        try hdrBuf.withUnsafeMutableBytes { raw in
            try recvAll(raw.baseAddress!, count: WireFrameHeader.byteCount)
        }
        let header = try hdrBuf.withUnsafeBytes { raw in
            try WireFrameHeader.decode(from: raw.baseAddress!)
        }
        if let expectedSenderRank, header.senderRank != expectedSenderRank {
            throw TransportError.unexpectedSenderRank(expected: expectedSenderRank, actual: header.senderRank)
        }
        guard header.clusterDigestPrefix == expectedDigestPrefix else {
            throw TransportError.clusterDigestMismatch
        }
        guard header.messageType == expectedType.rawValue else {
            throw TransportError.unexpectedMessageType(expected: expectedType.rawValue, actual: header.messageType)
        }
        guard header.sequenceID == expectedSequenceID else {
            throw TransportError.unexpectedSequenceID(expected: expectedSequenceID, actual: header.sequenceID)
        }
        guard header.payloadLength == expectedLength else {
            throw TransportError.unexpectedPayloadLength(expected: expectedLength, actual: header.payloadLength)
        }
        if expectedLength > 0 {
            try recvAll(payloadBuffer, count: Int(expectedLength))
        }
        return header
    }
}
