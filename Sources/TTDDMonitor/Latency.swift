import Darwin
import Foundation

/// Measures the network latency from node1 to the MacBook that owns the
/// interactive SSH session. node1 is the local node in the monitor, so its
/// "latency" is the round-trip time of the SSH path back to the client. The
/// monitor inherits `SSH_CONNECTION` from the session that launched it; the
/// client address is probed with a TCP connect to the MacBook's SSH port. A
/// closed port still produces an RST and therefore a valid network RTT; only
/// a timeout has no latency to report.
final class SSHLatencySampler {
    private let host: String?

    init() {
        let env = ProcessInfo.processInfo.environment
        let value = env["SSH_CONNECTION"] ?? env["SSH_CLIENT"] ?? ""
        host = value.split(separator: " ").first.map(String.init)
    }

    func sampleMilliseconds() -> Double? {
        guard let host, !host.isEmpty else {
            return nil
        }
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        hints.ai_flags = AI_NUMERICHOST
        var addresses: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(host, "22", &hints, &addresses) == 0, let first = addresses else {
            return nil
        }
        defer { freeaddrinfo(addresses) }
        var cursor: UnsafeMutablePointer<addrinfo>? = first
        var samples: [Double] = []
        while let address = cursor, samples.count < 3 {
            cursor = address.pointee.ai_next
            while samples.count < 3 {
                if let latency = Self.probe(
                    address: address.pointee, timeoutMilliseconds: 250
                ) {
                    samples.append(latency)
                } else {
                    break
                }
            }
        }
        guard !samples.isEmpty else {
            return nil
        }
        return samples.sorted()[samples.count / 2]
    }

    private static func probe(
        address: addrinfo, timeoutMilliseconds: Int32
    ) -> Double? {
        let fd = socket(address.ai_family, address.ai_socktype, address.ai_protocol)
        guard fd >= 0 else {
            return nil
        }
        defer { close(fd) }
        let flags = fcntl(fd, F_GETFL, 0)
        _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        let start = DispatchTime.now().uptimeNanoseconds
        let connectResult = connect(fd, address.ai_addr, address.ai_addrlen)
        if connectResult == 0 {
            return Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
        }
        if errno == ECONNREFUSED {
            return Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
        }
        guard errno == EINPROGRESS else {
            return nil
        }
        var descriptor = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
        let ready = poll(&descriptor, 1, timeoutMilliseconds)
        guard ready > 0 else {
            return nil
        }
        var socketError: Int32 = 0
        var errorLength = socklen_t(MemoryLayout<Int32>.size)
        guard getsockopt(fd, SOL_SOCKET, SO_ERROR, &socketError, &errorLength) == 0 else {
            return nil
        }
        guard socketError == 0 || socketError == ECONNREFUSED else {
            return nil
        }
        return Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
    }
}
