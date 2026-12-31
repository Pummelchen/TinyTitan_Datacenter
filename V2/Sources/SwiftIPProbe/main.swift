import Darwin
import Foundation

private let nextLocal = ["10.44.12.1", "10.44.23.1", "10.44.34.1", "10.44.41.2"]
private let nextPeer = ["10.44.12.2", "10.44.23.2", "10.44.34.2", "10.44.41.1"]
nonisolated(unsafe) private var messageBytes = 128
nonisolated(unsafe) private var rounds = 100
private let port: UInt16 = 45678

private enum ProbeError: Error {
    case posix(String, Int32)
    case invalidMessage
    case timeout
}

private func address(_ ip: String, port: UInt16) throws -> sockaddr_in {
    var result = sockaddr_in()
    result.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    result.sin_family = sa_family_t(AF_INET)
    result.sin_port = port.bigEndian
    guard inet_pton(AF_INET, ip, &result.sin_addr) == 1 else {
        throw ProbeError.posix("inet_pton", errno)
    }
    return result
}

private func withAddress<R>(
    _ address: inout sockaddr_in,
    _ operation: (UnsafePointer<sockaddr>, socklen_t) -> R
) -> R {
    withUnsafePointer(to: &address) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddr in
            operation(sockaddr, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
}

private func withMutableAddress<R>(
    _ address: inout sockaddr_in,
    _ operation: (UnsafeMutablePointer<sockaddr>, inout socklen_t) -> R
) -> R {
    withUnsafeMutablePointer(to: &address) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddr in
            var length = socklen_t(MemoryLayout<sockaddr_in>.size)
            return operation(sockaddr, &length)
        }
    }
}

private func bind(_ descriptor: Int32, ip: String, port: UInt16) throws {
    var local = try address(ip, port: port)
    let result = withAddress(&local) { pointer, length in
        Darwin.bind(descriptor, pointer, length)
    }
    guard result == 0 else { throw ProbeError.posix("bind \(ip):\(port)", errno) }
}

private func setTimeouts(_ descriptor: Int32) throws {
    var timeout = timeval(tv_sec: 5, tv_usec: 0)
    guard setsockopt(descriptor, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0,
        setsockopt(descriptor, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0
    else { throw ProbeError.posix("setsockopt", errno) }
}

private func makeSocket(_ type: Int32) throws -> Int32 {
    let descriptor = socket(AF_INET, type, 0)
    guard descriptor >= 0 else { throw ProbeError.posix("socket", errno) }
    do {
        if type == SOCK_STREAM {
            var noSigPipe = Int32(1)
            guard setsockopt(descriptor, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size)) == 0 else {
                throw ProbeError.posix("SO_NOSIGPIPE", errno)
            }
        }
        try setTimeouts(descriptor)
        return descriptor
    } catch {
        close(descriptor)
        throw error
    }
}

private func makeMessage(operation: UInt32, sequence: UInt32) -> [UInt8] {
    var message = [UInt8](repeating: 0, count: messageBytes)
    for index in 0..<4 {
        message[index] = UInt8(truncatingIfNeeded: operation >> (index * 8))
        message[4 + index] = UInt8(truncatingIfNeeded: sequence >> (index * 8))
    }
    for index in 8..<messageBytes {
        message[index] = UInt8(truncatingIfNeeded: index * 17 + Int(sequence) * 31)
    }
    return message
}

private func readUInt32(_ message: [UInt8], _ offset: Int) -> UInt32 {
    var value: UInt32 = 0
    for index in 0..<4 {
        value |= UInt32(message[offset + index]) << (index * 8)
    }
    return value
}

private func verify(_ message: [UInt8], operation: UInt32, sequence: UInt32) -> Bool {
    guard message.count == messageBytes,
        readUInt32(message, 0) == operation,
        readUInt32(message, 4) == sequence
    else { return false }
    for index in 8..<messageBytes where message[index] != UInt8(truncatingIfNeeded: index * 17 + Int(sequence) * 31) {
        return false
    }
    return true
}

private func sendDatagram(
    _ descriptor: Int32,
    _ message: [UInt8],
    destination: inout sockaddr_in
) throws {
    let result = withAddress(&destination) { pointer, length in
        message.withUnsafeBytes { raw in
            Darwin.sendto(descriptor, raw.baseAddress, raw.count, 0, pointer, length)
        }
    }
    guard result == message.count else { throw ProbeError.posix("sendto", errno) }
}

private func receiveDatagram(
    _ descriptor: Int32,
    source: inout sockaddr_in
) throws -> [UInt8] {
    var message = [UInt8](repeating: 0, count: messageBytes + 1)
    let count = withMutableAddress(&source) { pointer, length in
        message.withUnsafeMutableBytes { raw in
            Darwin.recvfrom(descriptor, raw.baseAddress, raw.count, 0, pointer, &length)
        }
    }
    if count < 0 { throw ProbeError.posix("recvfrom", errno) }
    guard count == messageBytes else { throw ProbeError.invalidMessage }
    return Array(message.prefix(messageBytes))
}

private func addressMatches(_ source: sockaddr_in, ip: String, port: UInt16?) throws -> Bool {
    let expected = try address(ip, port: port ?? 0)
    return source.sin_addr.s_addr == expected.sin_addr.s_addr && (port == nil || source.sin_port == expected.sin_port)
}

private func nowMilliseconds() -> UInt64 {
    DispatchTime.now().uptimeNanoseconds / 1_000_000
}

private func pollReadable(_ descriptor: Int32, milliseconds: Int32) throws -> Bool {
    var value = pollfd(fd: descriptor, events: Int16(POLLIN), revents: 0)
    let result = poll(&value, 1, milliseconds)
    if result == 0 { return false }
    guard result > 0 else { throw ProbeError.posix("poll", errno) }
    guard value.revents & Int16(POLLIN) != 0 else { throw ProbeError.posix("poll", EIO) }
    return true
}

private func sendTCP(_ descriptor: Int32, _ message: [UInt8]) throws {
    try message.withUnsafeBytes { raw in
        var sent = 0
        while sent < raw.count {
            guard let base = raw.baseAddress else { throw ProbeError.invalidMessage }
            let count = Darwin.send(descriptor, base.advanced(by: sent), raw.count - sent, 0)
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw ProbeError.posix("send TCP", errno) }
            sent += count
        }
    }
}

private func receiveTCP(_ descriptor: Int32) throws -> [UInt8] {
    var message = [UInt8](repeating: 0, count: messageBytes)
    var received = 0
    while received < messageBytes {
        let count = try message.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { throw ProbeError.invalidMessage }
            return Darwin.recv(descriptor, base.advanced(by: received), raw.count - received, 0)
        }
        if count < 0, errno == EINTR { continue }
        guard count > 0 else { throw ProbeError.posix("recv TCP", errno) }
        received += count
    }
    return message
}

private func runUDPServer(link: Int) throws {
    let descriptor = try makeSocket(SOCK_DGRAM)
    defer { close(descriptor) }
    try bind(descriptor, ip: nextPeer[link], port: port)
    for sequence in 0..<rounds {
        while true {
            var source = sockaddr_in()
            let request = try receiveDatagram(descriptor, source: &source)
            guard try addressMatches(source, ip: nextLocal[link], port: nil) else {
                throw ProbeError.invalidMessage
            }
            if verify(request, operation: 1, sequence: UInt32(sequence)) {
                try sendDatagram(descriptor, makeMessage(operation: 2, sequence: UInt32(sequence)), destination: &source)
                break
            }
            if sequence > 0, verify(request, operation: 1, sequence: UInt32(sequence - 1)) {
                try sendDatagram(descriptor, makeMessage(operation: 2, sequence: UInt32(sequence - 1)), destination: &source)
                continue
            }
            throw ProbeError.invalidMessage
        }
    }
    print("SWIFT-IP UDP server link=\(link) verified \(rounds) request/response rounds bytes=\(messageBytes)")
}

private func runUDPClient(link: Int) throws {
    let descriptor = try makeSocket(SOCK_DGRAM)
    defer { close(descriptor) }
    try bind(descriptor, ip: nextLocal[link], port: 0)
    var destination = try address(nextPeer[link], port: port)
    for sequence in 0..<rounds {
        let deadline = nowMilliseconds() + 5000
        while true {
            try sendDatagram(descriptor, makeMessage(operation: 1, sequence: UInt32(sequence)), destination: &destination)
            if try pollReadable(descriptor, milliseconds: 250) {
                var source = sockaddr_in()
                let response = try receiveDatagram(descriptor, source: &source)
                guard try addressMatches(source, ip: nextPeer[link], port: port) else {
                    throw ProbeError.invalidMessage
                }
                if verify(response, operation: 2, sequence: UInt32(sequence)) { break }
            }
            if nowMilliseconds() >= deadline { throw ProbeError.timeout }
        }
    }
    print("SWIFT-IP UDP client link=\(link) verified \(rounds) request/response rounds bytes=\(messageBytes)")
}

private func connectionIsEstablished(_ descriptor: Int32) -> Bool {
    var peer = sockaddr_in()
    let result = withMutableAddress(&peer) { pointer, length in
        Darwin.getpeername(descriptor, pointer, &length)
    }
    return result == 0
}

private func connectWithDeadline(localIP: String, destination: inout sockaddr_in) throws -> Int32 {
    let deadline = nowMilliseconds() + 5000
    while true {
        let descriptor = try makeSocket(SOCK_STREAM)
        do {
            try bind(descriptor, ip: localIP, port: 0)
        } catch {
            close(descriptor)
            throw error
        }
        let flags = fcntl(descriptor, F_GETFL, 0)
        guard flags >= 0, fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) == 0 else {
            let error = errno
            close(descriptor)
            throw ProbeError.posix("fcntl", error)
        }
        let result = withAddress(&destination) { pointer, length in
            Darwin.connect(descriptor, pointer, length)
        }
        var connected = result == 0 && connectionIsEstablished(descriptor)
        if !connected {
            let connectError = errno
            if connectError == EINPROGRESS || connectError == EALREADY {
                var value = pollfd(fd: descriptor, events: Int16(POLLOUT), revents: 0)
                let ready = poll(&value, 1, 250)
                if ready < 0, errno != EINTR {
                    let error = errno
                    close(descriptor)
                    throw ProbeError.posix("poll connect", error)
                }
                if ready > 0 {
                    var socketError = Int32(0)
                    var length = socklen_t(MemoryLayout<Int32>.size)
                    guard getsockopt(descriptor, SOL_SOCKET, SO_ERROR, &socketError, &length) == 0 else {
                        let error = errno
                        close(descriptor)
                        throw ProbeError.posix("SO_ERROR", error)
                    }
                    connected = socketError == 0 && connectionIsEstablished(descriptor)
                    if socketError != 0 && socketError != ECONNREFUSED && socketError != ETIMEDOUT && socketError != EHOSTUNREACH {
                        close(descriptor)
                        throw ProbeError.posix("connect", socketError)
                    }
                }
            } else if connectError != ECONNREFUSED && connectError != ETIMEDOUT && connectError != EHOSTUNREACH {
                close(descriptor)
                throw ProbeError.posix("connect", connectError)
            }
        }
        if connected {
            guard fcntl(descriptor, F_SETFL, flags) == 0 else {
                let error = errno
                close(descriptor)
                throw ProbeError.posix("fcntl restore", error)
            }
            return descriptor
        }
        close(descriptor)
        if nowMilliseconds() >= deadline { throw ProbeError.timeout }
        usleep(100_000)
    }
}

private func runTCPServer(link: Int) throws {
    let listener = try makeSocket(SOCK_STREAM)
    defer { close(listener) }
    var reuse = Int32(1)
    guard setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size)) == 0 else {
        throw ProbeError.posix("SO_REUSEADDR", errno)
    }
    let listenerFlags = fcntl(listener, F_GETFL, 0)
    guard listenerFlags >= 0, fcntl(listener, F_SETFL, listenerFlags | O_NONBLOCK) == 0 else {
        throw ProbeError.posix("fcntl listener", errno)
    }
    try bind(listener, ip: nextPeer[link], port: port)
    guard listen(listener, 1) == 0 else { throw ProbeError.posix("listen", errno) }
    guard try pollReadable(listener, milliseconds: 5000) else { throw ProbeError.timeout }
    let connection = accept(listener, nil, nil)
    guard connection >= 0 else { throw ProbeError.posix("accept", errno) }
    defer { close(connection) }
    try setTimeouts(connection)
    for sequence in 0..<rounds {
        let request = try receiveTCP(connection)
        guard verify(request, operation: 1, sequence: UInt32(sequence)) else { throw ProbeError.invalidMessage }
        try sendTCP(connection, makeMessage(operation: 2, sequence: UInt32(sequence)))
    }
    print("SWIFT-IP TCP server link=\(link) verified \(rounds) request/response rounds bytes=\(messageBytes)")
}

private func runTCPClient(link: Int) throws {
    var destination = try address(nextPeer[link], port: port)
    let descriptor = try connectWithDeadline(localIP: nextLocal[link], destination: &destination)
    defer { close(descriptor) }
    for sequence in 0..<rounds {
        try sendTCP(descriptor, makeMessage(operation: 1, sequence: UInt32(sequence)))
        let response = try receiveTCP(descriptor)
        guard verify(response, operation: 2, sequence: UInt32(sequence)) else { throw ProbeError.invalidMessage }
    }
    print("SWIFT-IP TCP client link=\(link) verified \(rounds) request/response rounds bytes=\(messageBytes)")
}

let arguments = Array(CommandLine.arguments.dropFirst())
guard arguments.count >= 3,
    arguments[1] == "--link",
    let link = Int(arguments[2]),
    link >= 0,
    link < 4,
    ["udp-server", "udp-client", "tcp-server", "tcp-client"].contains(arguments[0])
else {
    fputs("usage: ttdd-swift-ring-ip udp-server|udp-client|tcp-server|tcp-client --link <0..3> [--bytes N] [--rounds N]\n", stderr)
    exit(2)
}
var optionIndex = 3
while optionIndex < arguments.count {
    guard optionIndex + 1 < arguments.count,
        let value = Int(arguments[optionIndex + 1]),
        value > 0
    else {
        fputs("invalid size option\n", stderr)
        exit(2)
    }
    switch arguments[optionIndex] {
    case "--bytes" where value <= 16 * 1_024 * 1_024:
        messageBytes = value
    case "--rounds" where value <= 100_000:
        rounds = value
    default:
        fputs("invalid or excessive size option\n", stderr)
        exit(2)
    }
    optionIndex += 2
}
if messageBytes < 8 {
    fputs("payload must be at least 8 bytes\n", stderr)
    exit(2)
}
if arguments[0].hasPrefix("udp-"), messageBytes > 65_507 {
    fputs("UDP payload exceeds 65507 bytes\n", stderr)
    exit(2)
}
do {
    switch arguments[0] {
    case "udp-server": try runUDPServer(link: link)
    case "udp-client": try runUDPClient(link: link)
    case "tcp-server": try runTCPServer(link: link)
    default: try runTCPClient(link: link)
    }
} catch {
    fputs("SWIFT-IP \(arguments[0]) link=\(link) failed: \(error)\n", stderr)
    exit(1)
}
