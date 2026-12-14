import Darwin
import Foundation
import XCTest
@testable import CLI
@testable import Runtime

private final class ReceivedDataBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage = Data()

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return storage.count
    }

    var data: Data {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }

    func append(_ bytes: [UInt8], count: Int) {
        lock.lock()
        storage.append(bytes, count: count)
        lock.unlock()
    }
}

final class OpenAIServiceTransportTests: XCTestCase {
    func testInstalledChatTemplateRendersExactChatMLAndDetokenizes() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-tokenizer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let messages = [
            QwenChatMessage(role: "system", content: "ab"),
            QwenChatMessage(role: "user", content: "a"),
            QwenChatMessage(role: "assistant", content: "b"),
            QwenChatMessage(role: "user", content: "ab")
        ]
        let expected =
            "<|im_start|>system\nab<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n"
        let prompt = try tokenizer.formatChatPrompt(messages: messages)
        XCTAssertEqual(prompt, expected)
        XCTAssertEqual(tokenizer.decode(tokenizer.encode(prompt), skipSpecialTokens: false), expected)
        XCTAssertEqual(tokenizer.decode(tokenizer.encode(prompt), skipSpecialTokens: true), "ababab")
    }

    func testIncrementalDetokenizerEmitsStablePrefixDeltasAndSkipsSpecialTokens() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-detokenizer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        var decoder = QwenIncrementalDetokenizer(tokenizer: tokenizer)
        XCTAssertEqual(try decoder.append(2), "ab")
        XCTAssertEqual(try decoder.append(7), " a")
        XCTAssertEqual(try decoder.append(3), "")
        XCTAssertEqual(decoder.text, "ab a")
    }

    func testObservedNonMonotonicTokenBoundaryRemainsExact() async throws {
        let root = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid/tokenizer")
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("tokenizer.json").path) else {
            throw XCTSkip("installed model tokenizer is unavailable")
        }
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let observed = [17397, 488, 198, 1112, 830, 25, 1286, 283, 220, 18, 13, 24, 950, 434, 49684, 234]
        var decoder = QwenIncrementalDetokenizer(tokenizer: tokenizer)
        do {
            for token in observed { _ = try decoder.append(token) }
        } catch {
            print("DETOKENIZER emitted=\(String(reflecting: decoder.text))")
            print("DETOKENIZER canonical=\(String(reflecting: tokenizer.decode(observed)))")
            throw error
        }
        XCTAssertEqual(decoder.text, tokenizer.decode(observed))
        XCTAssertEqual(try decoder.finish(), "")
    }

    func testNonMonotonicTokenStreamNeverFailsAndFinishesExact() async throws {
        let root = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid/tokenizer")
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("tokenizer.json").path) else {
            throw XCTSkip("installed model tokenizer is unavailable")
        }
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        // Tail of the sequence that aborted an 8,205-token promoted-weight answer
        // with `nonMonotonicDetokenization(token: 29545)`.
        let observed = [8553, 8, 735, 189551, 318, 28767, 8, 735, 198, 91, 5342, 735, 2765, 248, 254, 29545]
        var decoder = QwenIncrementalDetokenizer(tokenizer: tokenizer)
        for token in observed {
            XCTAssertNoThrow(try decoder.append(token))
        }
        _ = try decoder.finish()
        XCTAssertEqual(decoder.text, tokenizer.decode(observed, skipSpecialTokens: true))
    }

    func testChatTemplateHonoursReasoningEffortAndThinkingSwitch() async throws {
        let root = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid/tokenizer")
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("tokenizer.json").path) else {
            throw XCTSkip("installed model tokenizer is unavailable")
        }
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let messages = [
            QwenChatMessage(role: "system", content: "Be brief."),
            QwenChatMessage(role: "user", content: "hi")
        ]
        let defaultPrompt = try tokenizer.formatChatPrompt(messages: messages)
        let lowPrompt = try tokenizer.formatChatPrompt(
            messages: messages, options: ChatTemplateOptions(reasoningEffort: "low"))
        let offPrompt = try tokenizer.formatChatPrompt(
            messages: messages, options: ChatTemplateOptions(enableThinking: false))

        XCTAssertTrue(defaultPrompt.contains("Reasoning effort is set to xhigh"))
        XCTAssertTrue(lowPrompt.contains("Reasoning effort is set to low"))
        XCTAssertFalse(lowPrompt.contains("set to xhigh"))
        XCTAssertFalse(offPrompt.contains("Reasoning effort is set to"))

        // The instruction is prepended inside the system turn.
        XCTAssertTrue(defaultPrompt.hasPrefix("<|im_start|>system\nReasoning effort is set to xhigh"))
        XCTAssertTrue(lowPrompt.hasPrefix("<|im_start|>system\nReasoning effort is set to low"))
        XCTAssertTrue(offPrompt.hasPrefix("<|im_start|>system\nBe brief.<|im_end|>\n"))

        // The template prefills the assistant turn: an open scratchpad when
        // thinking, and a closed empty one when it is disabled.
        XCTAssertTrue(defaultPrompt.hasSuffix("<|im_start|>assistant\n<think>\n"))
        XCTAssertTrue(lowPrompt.hasSuffix("<|im_start|>assistant\n<think>\n"))
        XCTAssertTrue(offPrompt.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        XCTAssertTrue(defaultPrompt.contains("Be brief.<|im_end|>"))
        XCTAssertThrowsError(
            try tokenizer.formatChatPrompt(
                messages: messages, options: ChatTemplateOptions(reasoningEffort: "max"))
        ) { error in
            XCTAssertEqual(error as? QwenRawTokenizerError, .unsupportedReasoningEffort("max"))
        }
    }

    func testPreserveThinkingRendersPriorReasoningIntoThePrompt() async throws {
        let root = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid/tokenizer")
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("tokenizer.json").path) else {
            throw XCTSkip("installed model tokenizer is unavailable")
        }
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let history = [
            QwenChatMessage(role: "user", content: "hi"),
            QwenChatMessage(role: "assistant", content: "Answer.", reasoningContent: "my reasoning"),
            QwenChatMessage(role: "user", content: "again")
        ]
        let preserved = try tokenizer.formatChatPrompt(
            messages: history, options: ChatTemplateOptions(preserveThinking: true))
        XCTAssertTrue(
            preserved.contains("<think>\nmy reasoning\n</think>\n\nAnswer."), preserved)
        let dropped = try tokenizer.formatChatPrompt(
            messages: history, options: ChatTemplateOptions(preserveThinking: false))
        XCTAssertFalse(dropped.contains("my reasoning"), dropped)
        XCTAssertTrue(dropped.contains("Answer."))
    }

    func testHTTPParserAcceptsExactBodyAndRejectsMalformedLengths() throws {
        let valid = try OpenAIHTTPRequest.parse(
            Data(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}".utf8
            ))
        XCTAssertEqual(valid.method, "POST")
        XCTAssertEqual(valid.path, "/v1/completions")
        XCTAssertEqual(valid.body, Data("{}".utf8))

        for raw in [
            "POST /v1/completions HTTP/1.1\r\nContent-Length: nope\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: +2\r\n\r\n{}",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 2.0\r\n\r\n{}",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}",
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n\r\n"
        ] {
            XCTAssertThrowsError(try OpenAIHTTPRequest.parse(Data(raw.utf8)), raw) {
                XCTAssertEqual($0 as? OpenAIHTTPRequestError, .invalidContentLength)
            }
        }
        XCTAssertThrowsError(
            try OpenAIHTTPRequest.parse(
                Data(
                    "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{".utf8
                ))
        ) {
            XCTAssertEqual($0 as? OpenAIHTTPRequestError, .incompleteBody)
        }
    }

    func testHTTPParserRejectsOversizedAndTransferEncodedRequests() {
        let oversized = "POST /v1/completions HTTP/1.1\r\nContent-Length: \(OpenAIClusterRouter.maxRequestBytes + 1)\r\n\r\n"
        XCTAssertThrowsError(try OpenAIHTTPRequest.parse(Data(oversized.utf8))) {
            XCTAssertEqual($0 as? OpenAIHTTPRequestError, .payloadTooLarge)
        }
        let chunked = "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        XCTAssertThrowsError(try OpenAIHTTPRequest.parse(Data(chunked.utf8))) {
            XCTAssertEqual($0 as? OpenAIHTTPRequestError, .unsupportedTransferEncoding)
        }
    }

    func testHTTPReadTimeoutConfigurationIsBounded() {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 0, 0) }
        )
        for timeout in [0, -1, Double.nan, Double.infinity, 1_000_000_000] {
            XCTAssertThrowsError(
                try OpenAIHTTPServer(
                    host: "127.0.0.1", port: 0, router: router, readTimeoutSeconds: timeout
                ))
        }
    }

    func testHTTPReadTimeoutReturns408() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 0, 0) }
        )
        let server = try OpenAIHTTPServer(
            host: "127.0.0.1", port: 0, router: router, readTimeoutSeconds: 0.1
        )
        defer { server.stop() }
        let accepted = expectation(description: "accept timed out request")
        Thread.detachNewThread {
            try? server.acceptOne()
            accepted.fulfill()
        }
        let client = try Self.connect(port: server.port)
        defer { Darwin.close(client) }
        let partial = Array("POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n".utf8)
        _ = partial.withUnsafeBytes { Darwin.write(client, $0.baseAddress, partial.count) }
        let response = try Self.readAvailable(from: client)
        wait(for: [accepted], timeout: 3)
        let text = String(decoding: response, as: UTF8.self)
        XCTAssertTrue(text.contains("HTTP/1.1 408"))
        XCTAssertTrue(text.contains("timed out"))
    }

    func testHTTPServerSurvivesClientResetBeforeRequest() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 0, 0) }
        )
        let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
        defer { server.stop() }
        let client = try Self.connect(port: server.port)
        var resetOnClose = linger(l_onoff: 1, l_linger: 0)
        XCTAssertEqual(
            setsockopt(client, SOL_SOCKET, SO_LINGER, &resetOnClose, socklen_t(MemoryLayout<linger>.size)), 0)
        Darwin.close(client)
        XCTAssertNoThrow(try server.acceptOne())
    }

    func testCompleteWriteDrainsLargeSocketPayload() throws {
        var descriptors: [Int32] = [0, 0]
        XCTAssertEqual(Darwin.socketpair(AF_UNIX, SOCK_STREAM, 0, &descriptors), 0)
        let writer = descriptors[0]
        let reader = descriptors[1]
        defer {
            Darwin.close(writer)
            Darwin.close(reader)
        }
        let payload = Data((0..<1_000_000).map { UInt8($0 % 251) })
        let read = expectation(description: "complete read")
        let received = ReceivedDataBox()
        Thread.detachNewThread {
            var buffer = [UInt8](repeating: 0, count: 8192)
            while received.count < payload.count {
                let count = Darwin.read(reader, &buffer, buffer.count)
                if count <= 0 { break }
                received.append(buffer, count: count)
            }
            read.fulfill()
        }
        try OpenAIHTTPServer.writeAll(to: writer, data: payload)
        wait(for: [read], timeout: 5)
        XCTAssertEqual(received.data, payload)
    }

    private static func makeTokenizerFixture(at root: URL) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let tokenizerJSON = """
            {"version":"1.0","truncation":null,"padding":null,"added_tokens":[
            {"id":3,"content":"<|im_start|>system\\n","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},
            {"id":4,"content":"<|im_start|>user\\n","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},
            {"id":5,"content":"<|im_start|>assistant\\n","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},
            {"id":6,"content":"<|im_end|>\\n","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},
            {"id":7,"content":" a","special":false,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}}
            """
        try Data(tokenizerJSON.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
        try Data("{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}".utf8)
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        let template =
            "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{% endfor %}{{ '<|im_start|>assistant\\n' }}"
        try Data(template.utf8).write(to: root.appendingPathComponent("chat_template.jinja"))
    }

    private static func connect(port: UInt16) throws -> Int32 {
        let client = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard client >= 0 else { throw POSIXError(.EIO) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        guard inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1 else {
            Darwin.close(client)
            throw POSIXError(.EAFNOSUPPORT)
        }
        let result = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(client, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard result == 0 else {
            Darwin.close(client)
            throw POSIXError(.ECONNREFUSED)
        }
        return client
    }

    private static func readAvailable(from client: Int32) throws -> Data {
        var timeout = timeval(tv_sec: 2, tv_usec: 0)
        guard setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0 else {
            throw POSIXError(.EIO)
        }
        var response = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = Darwin.read(client, &buffer, buffer.count)
            if count <= 0 { break }
            response.append(buffer, count: count)
        }
        return response
    }
}
