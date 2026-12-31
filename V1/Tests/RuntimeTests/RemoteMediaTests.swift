import Darwin
import Foundation
import XCTest
@testable import CLI

final class RemoteMediaTests: XCTestCase {
    private final class OneShotHTTPServer {
        let port: UInt16
        private let descriptor: Int32

        init(body: Data, contentType: String) throws {
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { throw NSError(domain: "socket", code: 1) }
            var reuse: Int32 = 1
            Darwin.setsockopt(
                fd, SOL_SOCKET, SO_REUSEADDR, &reuse,
                socklen_t(MemoryLayout<Int32>.size))
            var address = sockaddr_in()
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            address.sin_family = sa_family_t(AF_INET)
            address.sin_port = 0
            address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
            let bindResult = withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard bindResult == 0 else { throw NSError(domain: "bind", code: 2) }
            var length = socklen_t(MemoryLayout<sockaddr_in>.size)
            let nameResult = withUnsafeMutablePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.getsockname(fd, $0, &length)
                }
            }
            guard nameResult == 0 else { throw NSError(domain: "getsockname", code: 3) }
            let boundPort = UInt16(bigEndian: address.sin_port)
            guard Darwin.listen(fd, 1) == 0 else { throw NSError(domain: "listen", code: 4) }
            let serverFD = fd
            self.descriptor = fd
            self.port = boundPort
            DispatchQueue.global(qos: .userInitiated).async {
                let client = Darwin.accept(serverFD, nil, nil)
                guard client >= 0 else { return }
                defer { Darwin.close(client) }
                var request = [UInt8](repeating: 0, count: 4096)
                _ = Darwin.recv(client, &request, request.count, 0)
                let header =
                    "HTTP/1.1 200 OK\r\nContent-Type: \(contentType)\r\n"
                    + "Content-Length: \(body.count)\r\nConnection: close\r\n\r\n"
                var response = Data(header.utf8)
                response.append(body)
                response.withUnsafeBytes { raw in
                    guard let base = raw.bindMemory(to: UInt8.self).baseAddress else { return }
                    var sent = 0
                    while sent < raw.count {
                        let result = Darwin.send(client, base + sent, raw.count - sent, 0)
                        if result <= 0 { break }
                        sent += result
                    }
                }
                Darwin.shutdown(client, SHUT_RDWR)
            }
        }

        deinit { Darwin.close(descriptor) }

        var url: String { "http://127.0.0.1:\(port)/media" }
    }

    func testRemoteMediaFetchesImagesFromAllowedHosts() throws {
        let body = Data([0xFF, 0xD8, 0xFF, 0xD9])
        let server = try OneShotHTTPServer(body: body, contentType: "image/png")
        let fetched = try RemoteMediaFetcher.fetch(
            server.url, defaultMime: "image/png", allowPrivate: true)
        XCTAssertEqual(fetched.mime, "image/png")
        XCTAssertEqual(fetched.data, body)
    }

    func testRemoteMediaStreamingCapAndCompleteIPv6Filters() throws {
        // Streaming cap rejects oversized body before buffering whole payload.
        let large = Data(repeating: 0xAB, count: 8_192)
        let server = try OneShotHTTPServer(body: large, contentType: "image/png")
        XCTAssertThrowsError(
            try RemoteMediaFetcher.fetch(
                server.url, defaultMime: "image/png", maxBytes: 1_024, allowPrivate: true)
        ) { error in
            XCTAssertEqual(error as? RemoteMediaFetchError, .tooLarge)
        }

        // Complete IPv6 SSRF filter rejects NAT64/6to4/Teredo/documentation/zone-scoped addresses.
        XCTAssertFalse(RemoteMediaFetcher.isPublicIPString("64:ff9b::127.0.0.1"))
        XCTAssertFalse(RemoteMediaFetcher.isPublicIPString("64:ff9b::10.0.0.1"))
        XCTAssertTrue(RemoteMediaFetcher.isPublicIPString("64:ff9b::8.8.8.8"))
        XCTAssertFalse(RemoteMediaFetcher.isPublicIPString("2002:7f00:0001::1")) // 6to4 -> 127.0.0.1
        XCTAssertFalse(RemoteMediaFetcher.isPublicIPString("2001:0000:4136:e378:8000:63bf:3fff:fdd2")) // Teredo
        XCTAssertFalse(RemoteMediaFetcher.isPublicIPString("2001:db8::1")) // RFC 3849 doc
        XCTAssertFalse(RemoteMediaFetcher.isPublicIPString("fe80::1%en0")) // zone-scoped link-local
        XCTAssertTrue(RemoteMediaFetcher.isPublicIPString("2606:4700:4700::1111"))

        // Token-counting thread guard blocks remote media SSRF fetches.
        XCTAssertThrowsError(
            try RemoteMediaFetcher.withDisabled(true) {
                try RemoteMediaFetcher.fetch(
                    "http://93.184.216.34/image.png", defaultMime: "image/png", allowPrivate: true)
            }
        )
    }

    func testRemoteMediaRejectsNonPublicAddressesByDefault() throws {
        let server = try OneShotHTTPServer(body: Data([0xFF]), contentType: "image/png")
        XCTAssertThrowsError(
            try RemoteMediaFetcher.fetch(
                server.url, defaultMime: "image/png", allowPrivate: false)
        ) { error in
            guard case RemoteMediaFetchError.disallowedAddress = error else {
                return XCTFail("unexpected error: \(error)")
            }
        }
        XCTAssertThrowsError(
            try RemoteMediaFetcher.fetch(
                "ftp://example.com/media.png", defaultMime: "image/png", allowPrivate: false)
        ) { error in
            XCTAssertEqual(error as? RemoteMediaFetchError, .unsupportedScheme)
        }
    }

    func testChatAcceptsRemoteImageURL() throws {
        let key = "TTDD_REMOTE_MEDIA_ALLOW_PRIVATE"
        let previous = getenv(key).map { String(cString: $0) }
        setenv(key, "1", 1)
        defer {
            if let previous { setenv(key, previous, 1) } else { unsetenv(key) }
        }
        let body = Data([0xFF, 0xD8, 0xFF, 0xD9])
        let server = try OneShotHTTPServer(body: body, contentType: "image/png")
        var attachments: [OpenAIMediaAttachment] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { _, received, _, _ in
                attachments = received
                return OpenAIGenerationResult(
                    text: "ok", promptTokens: 1, completionTokens: 1, finishReason: .stop)
            })
        let request = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":[
              {"type":"text","text":"look"},
              {"type":"image_url","image_url":{"url":"\(server.url)"}}]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: request)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(attachments.count, 1)
        if case .image = attachments[0] {} else { XCTFail("expected an image attachment") }
    }
}
