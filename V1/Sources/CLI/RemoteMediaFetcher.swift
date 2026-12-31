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
    static let maxRedirects = 5

    private static let disableThreadKey = "ttdd.remoteMedia.disabled"

    static func withDisabled<T>(_ disabled: Bool, _ body: () throws -> T) rethrows -> T {
        let dict = Thread.current.threadDictionary
        let previous = dict[disableThreadKey] as? Bool
        if disabled {
            dict[disableThreadKey] = true
        } else {
            dict.removeObject(forKey: disableThreadKey)
        }
        defer {
            if let previous {
                dict[disableThreadKey] = previous
            } else {
                dict.removeObject(forKey: disableThreadKey)
            }
        }
        return try body()
    }

    static var isDisabledOnCurrentThread: Bool {
        (Thread.current.threadDictionary[disableThreadKey] as? Bool) == true
    }

    private final class StreamingCollector: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        let allowPrivate: Bool
        let maxBytes: Int
        private let semaphore = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var buffer = Data()
        private var response: URLResponse?
        private var terminalError: RemoteMediaFetchError?
        private var transportError: (any Error)?
        private var redirectCount = 0
        private var signaled = false

        init(allowPrivate: Bool, maxBytes: Int) {
            self.allowPrivate = allowPrivate
            self.maxBytes = max(1, maxBytes)
        }

        private func failOnce(_ error: RemoteMediaFetchError, task: URLSessionTask) {
            lock.lock()
            if terminalError == nil {
                terminalError = error
            }
            lock.unlock()
            task.cancel()
        }

        func urlSession(
            _ session: URLSession, task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            lock.lock()
            redirectCount += 1
            let count = redirectCount
            lock.unlock()
            if count > RemoteMediaFetcher.maxRedirects {
                failOnce(.transport("too many redirects"), task: task)
                completionHandler(nil)
                return
            }
            guard let url = request.url else {
                failOnce(.invalidURL, task: task)
                completionHandler(nil)
                return
            }
            do {
                let pinned = try RemoteMediaFetcher.prepareValidatedRequest(
                    url: url, originalRequest: request, allowPrivate: allowPrivate)
                completionHandler(pinned)
            } catch let err as RemoteMediaFetchError {
                failOnce(err, task: task)
                completionHandler(nil)
            } catch {
                failOnce(.transport(String(describing: error)), task: task)
                completionHandler(nil)
            }
        }

        func urlSession(
            _ session: URLSession, dataTask: URLSessionDataTask,
            didReceive response: URLResponse,
            completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
        ) {
            lock.lock()
            self.response = response
            lock.unlock()
            if response.expectedContentLength > Int64(maxBytes) {
                failOnce(.tooLarge, task: dataTask)
                completionHandler(.cancel)
                return
            }
            completionHandler(.allow)
        }

        func urlSession(
            _ session: URLSession, dataTask: URLSessionDataTask,
            didReceive data: Data
        ) {
            lock.lock()
            if buffer.count + data.count > maxBytes {
                if terminalError == nil {
                    terminalError = .tooLarge
                }
                lock.unlock()
                dataTask.cancel()
                return
            }
            buffer.append(data)
            lock.unlock()
        }

        func urlSession(
            _ session: URLSession, task: URLSessionTask,
            didFinishCollecting metrics: URLSessionTaskMetrics
        ) {
            guard !allowPrivate else { return }
            for transaction in metrics.transactionMetrics {
                if let remoteAddr = RemoteMediaFetcher.extractIPFromRemoteAddress(
                    transaction.remoteAddress),
                    !RemoteMediaFetcher.isPublicIPString(remoteAddr)
                {
                    failOnce(.disallowedAddress(remoteAddr), task: task)
                    return
                }
            }
        }

        func urlSession(
            _ session: URLSession, task: URLSessionTask,
            didCompleteWithError error: (any Error)?
        ) {
            lock.lock()
            self.transportError = error
            let shouldSignal = !signaled
            signaled = true
            lock.unlock()
            if shouldSignal {
                semaphore.signal()
            }
        }

        func wait(timeoutSeconds: Double) -> Bool {
            semaphore.wait(timeout: .now() + timeoutSeconds) == .success
        }

        func result() -> (Data, URLResponse?, RemoteMediaFetchError?, (any Error)?) {
            lock.lock()
            defer { lock.unlock() }
            return (buffer, response, terminalError, transportError)
        }
    }

    static func fetch(
        _ raw: String, defaultMime: String, maxBytes: Int = RemoteMediaFetcher.maxBytes,
        allowPrivate: Bool? = nil
    ) throws -> (mime: String, data: Data) {
        if isDisabledOnCurrentThread {
            throw RemoteMediaFetchError.transport(
                "remote media URL fetching is disabled on token-counting endpoints")
        }
        guard let url = URL(string: raw) else { throw RemoteMediaFetchError.invalidURL }
        let allowPrivate =
            allowPrivate
            ?? (ProcessInfo.processInfo.environment["TTDD_REMOTE_MEDIA_ALLOW_PRIVATE"] == "1")
        let initialRequest = try prepareValidatedRequest(
            url: url, originalRequest: URLRequest(url: url), allowPrivate: allowPrivate)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 20
        configuration.timeoutIntervalForResource = 60
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpShouldSetCookies = false
        configuration.httpCookieStorage = nil
        configuration.httpMaximumConnectionsPerHost = 1
        let collector = StreamingCollector(allowPrivate: allowPrivate, maxBytes: maxBytes)
        let session = URLSession(
            configuration: configuration, delegate: collector, delegateQueue: nil)
        let task = session.dataTask(with: initialRequest)
        task.resume()
        if !collector.wait(timeoutSeconds: 65) {
            task.cancel()
            session.invalidateAndCancel()
            throw RemoteMediaFetchError.timedOut
        }
        session.finishTasksAndInvalidate()
        let (data, response, terminalError, error) = collector.result()
        if let terminalError {
            throw terminalError
        }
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
        guard !data.isEmpty else { throw RemoteMediaFetchError.empty }
        guard data.count <= maxBytes else { throw RemoteMediaFetchError.tooLarge }
        let headerMime =
            http.value(forHTTPHeaderField: "Content-Type")?.split(separator: ";").first
            .map(String.init)
        let mime = headerMime ?? http.mimeType ?? defaultMime
        return (mime, data)
    }

    /// Resolves and validates every DNS A/AAAA record for `url`. For plain `http://`
    /// requests where TLS SNI is not involved, pins the connection URL directly to
    /// the first validated IP literal with an explicit `Host` header, eliminating
    /// DNS-rebinding TOCTOU between validation and socket connect; for `https://`,
    /// preserves hostname SNI/cert verification and re-verifies the connected peer
    /// IP via `URLSessionTaskMetrics.remoteAddress` before returning any bytes.
    private static func prepareValidatedRequest(
        url: URL, originalRequest: URLRequest, allowPrivate: Bool
    ) throws -> URLRequest {
        let resolvedLiteral = try validate(url, allowPrivate: allowPrivate)
        var req = originalRequest
        req.url = url
        if !allowPrivate,
            url.scheme?.lowercased() == "http",
            let literal = resolvedLiteral,
            let host = url.host,
            var components = URLComponents(url: url, resolvingAgainstBaseURL: false)
        {
            let hostHeader = url.port.map { "\(host):\($0)" } ?? host
            let bracketed = literal.contains(":") && !literal.hasPrefix("[")
                ? "[\(literal)]" : literal
            components.percentEncodedHost = bracketed
            if let pinnedURL = components.url {
                req.url = pinnedURL
                if req.value(forHTTPHeaderField: "Host") == nil {
                    req.setValue(hostHeader, forHTTPHeaderField: "Host")
                }
            }
        }
        return req
    }

    @discardableResult
    static func validate(_ url: URL, allowPrivate: Bool) throws -> String? {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
            throw RemoteMediaFetchError.unsupportedScheme
        }
        guard url.user == nil, url.password == nil else { throw RemoteMediaFetchError.invalidURL }
        guard let host = url.host, !host.isEmpty else { throw RemoteMediaFetchError.invalidURL }
        if allowPrivate { return nil }
        let bareHost = host.hasPrefix("[") && host.hasSuffix("]")
            ? String(host.dropFirst().dropLast())
            : host
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        var result: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(bareHost, nil, &hints, &result) == 0, let first = result else {
            throw RemoteMediaFetchError.transport("unable to resolve host \(host)")
        }
        defer { freeaddrinfo(result) }
        var pointer: UnsafeMutablePointer<addrinfo>? = first
        var sawAddress = false
        var firstPublicLiteral: String?
        while let current = pointer {
            defer { pointer = current.pointee.ai_next }
            guard let address = current.pointee.ai_addr else { continue }
            let family = address.pointee.sa_family
            if family == UInt8(AF_INET) {
                sawAddress = true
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
                if firstPublicLiteral == nil {
                    firstPublicLiteral = "\(bytes[0]).\(bytes[1]).\(bytes[2]).\(bytes[3])"
                }
            } else if family == UInt8(AF_INET6) {
                sawAddress = true
                var addressBytes = [UInt8](repeating: 0, count: 16)
                let scopeID = address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { pointer -> UInt32 in
                    withUnsafeBytes(of: pointer.pointee.sin6_addr) { raw in
                        addressBytes = Array(raw.bindMemory(to: UInt8.self))
                    }
                    return pointer.pointee.sin6_scope_id
                }
                if scopeID != 0 || !isPublicIPv6(addressBytes) {
                    throw RemoteMediaFetchError.disallowedAddress(host)
                }
                if firstPublicLiteral == nil {
                    var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
                    let ok = address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { ptr in
                        var in6 = ptr.pointee.sin6_addr
                        return inet_ntop(AF_INET6, &in6, &buf, socklen_t(INET6_ADDRSTRLEN)) != nil
                    }
                    if ok {
                        let rawBytes = buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                        firstPublicLiteral = String(decoding: rawBytes, as: UTF8.self)
                    }
                }
            }
        }
        guard sawAddress else {
            throw RemoteMediaFetchError.transport("unable to resolve host \(host)")
        }
        return firstPublicLiteral
    }

    static func extractIPFromRemoteAddress(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        // Bracketed IPv6 with optional port: `[2606:4700::1]:443`
        if trimmed.hasPrefix("["), let closeBracket = trimmed.firstIndex(of: "]") {
            return String(trimmed[trimmed.index(after: trimmed.startIndex)..<closeBracket])
        }
        // IPv4 with port (`1.2.3.4:443`) vs bare IPv6 (`2606:4700::1` has >= 2 colons)
        let colonCount = trimmed.filter { $0 == ":" }.count
        if colonCount == 1, let colon = trimmed.lastIndex(of: ":") {
            return String(trimmed[..<colon])
        }
        return trimmed
    }

    static func isPublicIPString(_ raw: String) -> Bool {
        var cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("["), cleaned.hasSuffix("]") {
            cleaned = String(cleaned.dropFirst().dropLast())
        }
        if cleaned.contains("%") {
            // Zone-scoped IPv6 literal (`fe80::1%en0`) is never globally routable public space.
            return false
        }
        var v4 = in_addr()
        if cleaned.withCString({ inet_pton(AF_INET, $0, &v4) }) == 1 {
            let ip = UInt32(bigEndian: v4.s_addr)
            let bytes = [
                UInt8((ip >> 24) & 0xFF), UInt8((ip >> 16) & 0xFF),
                UInt8((ip >> 8) & 0xFF), UInt8(ip & 0xFF)
            ]
            return isPublicIPv4(bytes)
        }
        var v6 = in6_addr()
        if cleaned.withCString({ inet_pton(AF_INET6, $0, &v6) }) == 1 {
            var bytes = [UInt8](repeating: 0, count: 16)
            withUnsafeBytes(of: v6) { rawBuf in
                bytes = Array(rawBuf.bindMemory(to: UInt8.self))
            }
            return isPublicIPv6(bytes)
        }
        return false
    }

    private static func isIPv4MappedOrCompatible(_ bytes: [UInt8]) -> Bool {
        guard bytes.count == 16 else { return false }
        // ::ffff:0:0/96 (IPv4-mapped), ::ffff:0:0:0/96 (SIIT IPv4-translated), or ::/96 (IPv4-compatible)
        if bytes[0..<10].allSatisfy({ $0 == 0 }), bytes[10] == 0xFF, bytes[11] == 0xFF {
            return true
        }
        if bytes[0..<8].allSatisfy({ $0 == 0 }), bytes[8] == 0xFF, bytes[9] == 0xFF,
            bytes[10] == 0x00, bytes[11] == 0x00
        {
            return true
        }
        if bytes[0..<12].allSatisfy({ $0 == 0 }), !bytes[12..<16].allSatisfy({ $0 == 0 }),
            !(bytes[12] == 0 && bytes[13] == 0 && bytes[14] == 0 && bytes[15] == 1)
        {
            return true
        }
        return false
    }

    static func isPublicIPv4(_ b: [UInt8]) -> Bool {
        guard b.count == 4 else { return false }
        if b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 { return false }
        if b[0] == 100, (64...127).contains(b[1]) { return false }
        if b[0] == 169, b[1] == 254 { return false }
        if b[0] == 172, (16...31).contains(b[1]) { return false }
        if b[0] == 192, b[1] == 168 { return false }
        if b[0] == 192, b[1] == 0, b[2] == 0 { return false }
        if b[0] == 192, b[1] == 0, b[2] == 2 { return false } // TEST-NET-1 192.0.2.0/24
        if b[0] == 192, b[1] == 88, b[2] == 99 { return false } // 6to4 relay anycast 192.88.99.0/24
        if b[0] == 198, (18...19).contains(b[1]) { return false }
        if b[0] == 198, b[1] == 51, b[2] == 100 { return false }
        if b[0] == 203, b[1] == 0, b[2] == 113 { return false }
        return true
    }

    static func isPublicIPv6(_ b: [UInt8]) -> Bool {
        guard b.count == 16 else { return false }
        if b.allSatisfy({ $0 == 0 }) { return false }  // ::
        if b.dropFirst(15).allSatisfy({ $0 == 0 }) && b[15] == 1 { return false }  // ::1
        if isIPv4MappedOrCompatible(b) {
            return isPublicIPv4(Array(b[12..<16]))
        }
        // NAT64 well-known prefix 64:ff9b::/96 and local-use 64:ff9b:1::/48 (RFC 6052 / RFC 8215)
        if b[0] == 0x00, b[1] == 0x64, b[2] == 0xFF, b[3] == 0x9B {
            if b[4..<12].allSatisfy({ $0 == 0 }) {
                return isPublicIPv4(Array(b[12..<16]))
            }
            if b[4] == 0x00, b[5] == 0x01 {
                return false
            }
        }
        // 6to4 2002::/16 embeds an IPv4 address in bytes 2..<6
        if b[0] == 0x20, b[1] == 0x02 {
            return isPublicIPv4(Array(b[2..<6]))
        }
        // Teredo 2001:0000::/32 obfuscates client IPv4 via bitwise NOT in bytes 12..<16 (disallow tunnel altogether)
        if b[0] == 0x20, b[1] == 0x01, b[2] == 0x00, b[3] == 0x00 {
            return false
        }
        // Benchmarking 2001:2::/48 (RFC 5180)
        if b[0] == 0x20, b[1] == 0x01, b[2] == 0x00, b[3] == 0x02, b[4] == 0x00, b[5] == 0x00 {
            return false
        }
        // Documentation 2001:db8::/32 (RFC 3849) & 3fff::/20 (RFC 9637)
        if b[0] == 0x20, b[1] == 0x01, b[2] == 0x0D, b[3] == 0xB8 {
            return false
        }
        if b[0] == 0x3F, (b[1] & 0xF0) == 0xF0 {
            return false
        }
        // Discard-only 100::/64 (RFC 6666)
        if b[0] == 0x01, b[1] == 0x00, b[2..<8].allSatisfy({ $0 == 0 }) {
            return false
        }
        if b[0] == 0xFE, (b[1] & 0xC0) == 0x80 { return false }  // fe80::/10 link-local
        if b[0] == 0xFE, (b[1] & 0xC0) == 0xC0 { return false }  // fec0::/10 site-local (deprecated)
        if (b[0] & 0xFE) == 0xFC { return false }  // fc00::/7 unique-local
        if b[0] == 0xFF { return false }  // ff00::/8 multicast
        return true
    }
}
