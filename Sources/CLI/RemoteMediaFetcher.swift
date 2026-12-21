import Darwin
import Foundation

enum RemoteMediaFetchError: Error, Equatable, CustomStringConvertible {
    case invalidURL
    case unsupportedScheme
    case disallowedAddress(String)
    case tooLarge
    case empty
    case httpStatus(Int)
    case timedOut
    case transport(String)

    var description: String {
        switch self {
        case .invalidURL:
            return "invalid remote media URL"
        case .unsupportedScheme:
            return "remote media URLs must use http or https"
        case .disallowedAddress(let detail):
            return "remote media URL resolves to a non-public address (\(detail))"
        case .tooLarge:
            return "remote media exceeds the \(RemoteMediaFetcher.maxBytes / (1024 * 1024)) MiB limit"
        case .empty:
            return "remote media response is empty"
        case .httpStatus(let status):
            return "remote media request returned HTTP \(status)"
        case .timedOut:
            return "remote media request timed out"
        case .transport(let detail):
            return "remote media request failed: \(detail)"
        }
    }
}

/// A bounded, synchronous remote-media fetch for HTTP(S) image/PDF/video URLs.
/// Loopback, private, link-local, CGNAT, multicast and documentation address
/// space is rejected by default; set `TTDD_REMOTE_MEDIA_ALLOW_PRIVATE=1` for a
/// trusted local test environment. Redirects are revalidated before they are
/// followed.
enum RemoteMediaFetcher {
    static let maxBytes = 64 * 1024 * 1024

    private final class Box: @unchecked Sendable {
        let lock = NSLock()
        var data: Data?
        var response: URLResponse?
        var error: (any Error)?

        func set(data: Data?, response: URLResponse?, error: (any Error)?) {
            lock.lock()
            self.data = data
            self.response = response
            self.error = error
            lock.unlock()
        }

        func read() -> (Data?, URLResponse?, (any Error)?) {
            lock.lock()
            defer { lock.unlock() }
            return (data, response, error)
        }
    }

    private final class Delegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        let allowPrivate: Bool

        init(allowPrivate: Bool) {
            self.allowPrivate = allowPrivate
        }

        func urlSession(
            _ session: URLSession, task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            guard let url = request.url,
                (try? RemoteMediaFetcher.validate(url, allowPrivate: allowPrivate)) != nil
            else {
                completionHandler(nil)
                return
            }
            completionHandler(request)
        }
    }

    static func fetch(
        _ raw: String, defaultMime: String, maxBytes: Int = RemoteMediaFetcher.maxBytes,
        allowPrivate: Bool? = nil
    ) throws -> (mime: String, data: Data) {
        guard let url = URL(string: raw) else { throw RemoteMediaFetchError.invalidURL }
        let allowPrivate =
            allowPrivate
            ?? (ProcessInfo.processInfo.environment["TTDD_REMOTE_MEDIA_ALLOW_PRIVATE"] == "1")
        try validate(url, allowPrivate: allowPrivate)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 20
        configuration.timeoutIntervalForResource = 60
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpShouldSetCookies = false
        configuration.httpCookieStorage = nil
        configuration.httpMaximumConnectionsPerHost = 1
        let delegate = Delegate(allowPrivate: allowPrivate)
        let session = URLSession(
            configuration: configuration, delegate: delegate, delegateQueue: nil)
        let box = Box()
        let semaphore = DispatchSemaphore(value: 0)
        let task = session.dataTask(with: url) { data, response, error in
            box.set(data: data, response: response, error: error)
            semaphore.signal()
        }
        task.resume()
        if semaphore.wait(timeout: .now() + 65) == .timedOut {
            task.cancel()
            session.invalidateAndCancel()
            throw RemoteMediaFetchError.timedOut
        }
        session.finishTasksAndInvalidate()
        let (data, response, error) = box.read()
        if let error {
            if let urlError = error as? URLError, urlError.code == .timedOut {
                throw RemoteMediaFetchError.timedOut
            }
            throw RemoteMediaFetchError.transport(error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else {
            throw RemoteMediaFetchError.transport("missing HTTP response")
        }
        guard (200..<300).contains(http.statusCode) else {
            throw RemoteMediaFetchError.httpStatus(http.statusCode)
        }
        guard let data, !data.isEmpty else { throw RemoteMediaFetchError.empty }
        guard data.count <= maxBytes else { throw RemoteMediaFetchError.tooLarge }
        let headerMime =
            http.value(forHTTPHeaderField: "Content-Type")?.split(separator: ";").first
            .map(String.init)
        let mime = headerMime ?? http.mimeType ?? defaultMime
        return (mime, data)
    }

    private static func validate(_ url: URL, allowPrivate: Bool) throws {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
            throw RemoteMediaFetchError.unsupportedScheme
        }
        guard url.user == nil, url.password == nil else { throw RemoteMediaFetchError.invalidURL }
        guard let host = url.host, !host.isEmpty else { throw RemoteMediaFetchError.invalidURL }
        if allowPrivate { return }
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        hints.ai_flags = AI_ADDRCONFIG
        var result: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(host, nil, &hints, &result) == 0, let first = result else {
            throw RemoteMediaFetchError.transport("unable to resolve host \(host)")
        }
        defer { freeaddrinfo(result) }
        var pointer: UnsafeMutablePointer<addrinfo>? = first
        var sawAddress = false
        while let current = pointer {
            defer { pointer = current.pointee.ai_next }
            guard let address = current.pointee.ai_addr else { continue }
            sawAddress = true
            let family = address.pointee.sa_family
            if family == UInt8(AF_INET) {
                let ip = address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) {
                    UInt32(bigEndian: $0.pointee.sin_addr.s_addr)
                }
                let bytes = [
                    UInt8((ip >> 24) & 0xFF), UInt8((ip >> 16) & 0xFF),
                    UInt8((ip >> 8) & 0xFF), UInt8(ip & 0xFF)
                ]
                if !isPublicIPv4(bytes) {
                    throw RemoteMediaFetchError.disallowedAddress(host)
                }
            } else if family == UInt8(AF_INET6) {
                var addressBytes = [UInt8](repeating: 0, count: 16)
                address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { pointer in
                    withUnsafeBytes(of: pointer.pointee.sin6_addr) { raw in
                        addressBytes = Array(raw.bindMemory(to: UInt8.self))
                    }
                }
                if isIPv4Mapped(addressBytes) {
                    if !isPublicIPv4(Array(addressBytes.suffix(4))) {
                        throw RemoteMediaFetchError.disallowedAddress(host)
                    }
                } else if !isPublicIPv6(addressBytes) {
                    throw RemoteMediaFetchError.disallowedAddress(host)
                }
            }
        }
        guard sawAddress else {
            throw RemoteMediaFetchError.transport("unable to resolve host \(host)")
        }
    }

    private static func isIPv4Mapped(_ bytes: [UInt8]) -> Bool {
        bytes.count == 16 && bytes[0..<10].allSatisfy { $0 == 0 }
            && bytes[10] == 0xFF && bytes[11] == 0xFF
    }

    private static func isPublicIPv4(_ b: [UInt8]) -> Bool {
        guard b.count == 4 else { return false }
        if b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 { return false }
        if b[0] == 100, (64...127).contains(b[1]) { return false }
        if b[0] == 169, b[1] == 254 { return false }
        if b[0] == 172, (16...31).contains(b[1]) { return false }
        if b[0] == 192, b[1] == 168 { return false }
        if b[0] == 192, b[1] == 0, b[2] == 0 { return false }
        if b[0] == 198, (18...19).contains(b[1]) { return false }
        if b[0] == 198, b[1] == 51, b[2] == 100 { return false }
        if b[0] == 203, b[1] == 0, b[2] == 113 { return false }
        return true
    }

    private static func isPublicIPv6(_ b: [UInt8]) -> Bool {
        guard b.count == 16 else { return false }
        if b.allSatisfy({ $0 == 0 }) { return false }  // ::
        if b.dropFirst(15).allSatisfy({ $0 == 0 }) && b[15] == 1 { return false }  // ::1
        if b[0] == 0xFE, (b[1] & 0xC0) == 0x80 { return false }  // fe80::/10
        if (b[0] & 0xFE) == 0xFC { return false }  // fc00::/7
        if b[0] == 0xFF { return false }  // ff00::/8
        return true
    }
}
