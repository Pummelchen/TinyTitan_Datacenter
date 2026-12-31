import Darwin
import Foundation
import XCTest
@testable import CLI
@testable import Runtime

final class OpenAIServerTests: XCTestCase {
    func testRoutesWithQueryAndUsesEarliestStop() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("helloFIRSTlaterLAST", 1, 1) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,"stop_sequences":["LAST","FIRST"],
             "messages":[{"role":"user","content":"hello"}]}
            """.utf8)
        for path in ["/v1/messages", "/v1/messages?beta=true"] {
            let response = router.handle(method: "POST", path: path, body: body)
            XCTAssertEqual(response.statusCode, 200)
            let json = try jsonObject(response)
            let content = try XCTUnwrap(json["content"] as? [[String: Any]])
            XCTAssertEqual(content.first?["text"] as? String, "hello")
        }
    }

    func testAssistantToolCallHistoryArgumentsBecomeObjects() throws {
        let body = Data(
            """
            {"role":"assistant","content":"","tool_calls":[
              {"id":"call_1","type":"function",
               "function":{"name":"shell","arguments":"{\\\"command\\\":\\\"ls -la\\\",\\\"timeout\\\":60}"}}
            ]}
            """.utf8)
        let message = try JSONDecoder().decode(OpenAIChatMessage.self, from: body)
        let call = try XCTUnwrap(message.toolCalls?.first?.objectValue)
        let function = try XCTUnwrap(call["function"]?.objectValue)
        let arguments = try XCTUnwrap(function["arguments"]?.objectValue)
        XCTAssertEqual(arguments["command"], .string("ls -la"))
        XCTAssertEqual(arguments["timeout"], .number(60))

        // An already-decoded object must survive unchanged.
        let objectBody = Data(
            """
            {"role":"assistant","content":"","tool_calls":[
              {"id":"call_2","type":"function",
               "function":{"name":"shell","arguments":{"command":"pwd"}}}
            ]}
            """.utf8)
        let objectMessage = try JSONDecoder().decode(OpenAIChatMessage.self, from: objectBody)
        let objectFunction = try XCTUnwrap(
            objectMessage.toolCalls?.first?.objectValue?["function"]?.objectValue)
        XCTAssertEqual(
            objectFunction["arguments"]?.objectValue?["command"], .string("pwd"))
    }

    func testHeaderValuesStayOnOneLine() {
        let response = OpenAIHTTPResponse(
            statusCode: 200, statusText: "OK\r\nUnexpected: value",
            contentType: "text/plain\nUnexpected: value", body: Data())
        for data in [response.serialize(), response.serializeStreamingHeaders()] {
            XCTAssertFalse(String(decoding: data, as: UTF8.self).contains("Unexpected:"))
        }
    }

    func testAdapterErrorsHideInternalDetails() {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in throw OpenAIServerError.socketFailed("internal detail", EIO) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,"input":"hello",
             "messages":[{"role":"user","content":"hello"}]}
            """.utf8)
        for path in ["/v1/messages", "/v1/responses"] {
            let response = router.handle(method: "POST", path: path, body: body)
            XCTAssertEqual(response.statusCode, 500)
            XCTAssertFalse(String(decoding: response.body, as: UTF8.self).contains("internal detail"))
        }
    }

    func testHealthReadyAndModelsEndpoints() throws {
        var ready = false
        let router = OpenAIClusterRouter(
            readinessCheck: { ready },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        XCTAssertEqual(router.handle(method: "GET", path: "/health", body: Data()).statusCode, 200)
        XCTAssertEqual(router.handle(method: "GET", path: "/ready", body: Data()).statusCode, 503)
        ready = true
        XCTAssertEqual(router.handle(method: "GET", path: "/ready", body: Data()).statusCode, 200)
        let models = router.handle(method: "GET", path: "/v1/models", body: Data())
        XCTAssertEqual(models.statusCode, 200)
        let decoded = try JSONDecoder().decode(OpenAIModelList.self, from: models.body)
        XCTAssertEqual(decoded.data.first?.id, OpenAIModelIdentity.current)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: models.body) as? [String: Any])
        let model = try XCTUnwrap((object["data"] as? [[String: Any]])?.first)
        XCTAssertGreaterThan(try XCTUnwrap(model["created"] as? Int), 0)
    }

    func testModelsEndpointAdvertisesInstalledMediaCapabilities() throws {
        let capabilities = OpenAIModelCapabilities(
            vision: true, video: true, pdf: true, contextWindow: 262_144)
        let router = OpenAIClusterRouter(
            modelCapabilities: capabilities,
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let models = router.handle(method: "GET", path: "/v1/models", body: Data())
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: models.body) as? [String: Any])
        let model = try XCTUnwrap((object["data"] as? [[String: Any]])?.first)
        XCTAssertEqual(model["context_length"] as? Int, 262_144)
        XCTAssertEqual(model["max_model_len"] as? Int, 262_144)
        let architecture = try XCTUnwrap(model["architecture"] as? [String: Any])
        XCTAssertEqual(
            architecture["input_modalities"] as? [String],
            ["text", "image", "pdf", "video"])
        let flags = try XCTUnwrap(model["capabilities"] as? [String: Any])
        XCTAssertEqual(flags["vision"] as? Bool, true)
        XCTAssertEqual(flags["pdf"] as? Bool, true)
        XCTAssertEqual(flags["video"] as? Bool, true)
        XCTAssertEqual(flags["tools"] as? Bool, false)
        let meta = try XCTUnwrap(model["meta"] as? [String: Any])
        XCTAssertEqual(meta["n_ctx"] as? Int, 262_144)
        XCTAssertEqual(meta["multimodal"] as? Bool, true)
    }

    func testModelsEndpointAdvertisesDiscoveryFields() throws {
        // Mirrors the sister project's `/v1/models` contract so a client can tell
        // what the install honours before sending media.
        let capabilities = OpenAIModelCapabilities(
            vision: true, video: true, pdf: true, reasoning: true, contextWindow: 262_144)
        let router = OpenAIClusterRouter(
            modelCapabilities: capabilities,
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        let models = router.handle(method: "GET", path: "/v1/models", body: Data())
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: models.body) as? [String: Any])
        let model = try XCTUnwrap((object["data"] as? [[String: Any]])?.first)
        XCTAssertEqual(
            model["input_modalities"] as? [String], ["text", "image", "pdf", "video"])
        let architecture = try XCTUnwrap(model["architecture"] as? [String: Any])
        XCTAssertEqual(architecture["modality"] as? String, "text+image+pdf+video->text")
        let flags = try XCTUnwrap(model["capabilities"] as? [String: Any])
        XCTAssertEqual(flags["streaming"] as? Bool, true)
        XCTAssertEqual(flags["reasoning"] as? Bool, true)
    }

    func testGIFContentIsAcceptedAsAnImage() throws {
        // Clients pass GIF through unchanged; ImageIO decodes the first frame, so
        // the server must not classify it as a document.
        let gif = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
        let body = Data(
            """
            {"role":"user","content":[{"type":"image_url",
             "image_url":{"url":"data:image/gif;base64,\(gif)"}}]}
            """.utf8)
        let message = try JSONDecoder().decode(OpenAIChatMessage.self, from: body)
        XCTAssertEqual(message.attachments, [.image(try XCTUnwrap(Data(base64Encoded: gif)))])
    }

    func testTextOnlyModelAdvertisesNoMedia() throws {
        let router = OpenAIClusterRouter(
            modelCapabilities: .textOnly(contextWindow: 32_768),
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let models = router.handle(method: "GET", path: "/v1/models", body: Data())
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: models.body) as? [String: Any])
        let model = try XCTUnwrap((object["data"] as? [[String: Any]])?.first)
        let architecture = try XCTUnwrap(model["architecture"] as? [String: Any])
        XCTAssertEqual(architecture["input_modalities"] as? [String], ["text"])
        let flags = try XCTUnwrap(model["capabilities"] as? [String: Any])
        XCTAssertEqual(flags["vision"] as? Bool, false)
        XCTAssertEqual((model["meta"] as? [String: Any])?["multimodal"] as? Bool, false)
    }

    func testAudioContentPartIsRejectedExplicitly() throws {
        let body = Data(
            """
            {"model":"m","messages":[{"role":"user","content":[
              {"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}
            ]}]}
            """.utf8)
        XCTAssertThrowsError(
            try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: body))
    }

    func testChatPromptUsesExactChatMLForSystemUserAndAssistantTurns() throws {
        var capturedPrompt = ""
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, maxTok in
                capturedPrompt = prompt
                XCTAssertEqual(maxTok, 16)
                return ("hello", 2, 1)
            }
        )
        let req = OpenAIChatCompletionRequest(
            model: OpenAIModelIdentity.current,
            messages: [
                OpenAIChatMessage(role: "system", content: " Be precise. \n"),
                OpenAIChatMessage(role: "user", content: "hi"),
                OpenAIChatMessage(role: "assistant", content: "hello"),
                OpenAIChatMessage(role: "user", content: "again")
            ],
            maxTokens: 16,
            stream: false
        )
        let res = router.handle(method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req))
        XCTAssertEqual(res.statusCode, 200)
        XCTAssertEqual(
            capturedPrompt,
            "<|im_start|>system\nBe precise.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n"
        )
    }

    func testResponsesHaveUniqueIDsCreatedUsageAndCorrectFinishReason() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, maxTok in ("hello", 3, maxTok) }
        )
        let req = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "hello", maxTokens: 2, stream: false
        )
        let body = try JSONEncoder().encode(req)
        let first = try jsonObject(router.handle(method: "POST", path: "/v1/completions", body: body))
        let second = try jsonObject(router.handle(method: "POST", path: "/v1/completions", body: body))
        let firstID = try XCTUnwrap(first["id"] as? String)
        XCTAssertNotEqual(firstID, second["id"] as? String)
        XCTAssertTrue(firstID.hasPrefix("cmpl-"))
        XCTAssertGreaterThan(try XCTUnwrap(first["created"] as? Int), 0)
        let choice = try XCTUnwrap((first["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "length")
        let usage = try XCTUnwrap(first["usage"] as? [String: Any])
        XCTAssertEqual(usage["prompt_tokens"] as? Int, 3)
        XCTAssertEqual(usage["completion_tokens"] as? Int, 2)
        XCTAssertEqual(usage["total_tokens"] as? Int, 5)
    }

    func testStopFinishReasonWhenGenerationEndsBeforeTokenLimit() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("done", 4, 1) }
        )
        let req = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "hello", maxTokens: 8, stream: false
        )
        let object = try jsonObject(
            router.handle(
                method: "POST", path: "/v1/completions", body: JSONEncoder().encode(req)
            ))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "stop")
    }

    func testUnknownModelIsRejectedBeforeGeneration() throws {
        var generated = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                generated = true
                return ("bad", 0, 0)
            }
        )
        let req = OpenAICompletionRequest(model: "other", prompt: "hello", maxTokens: 4, stream: false)
        let response = router.handle(
            method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(req)
        )
        XCTAssertEqual(response.statusCode, 404)
        XCTAssertFalse(generated)
    }

    func testChatSSEHasSeparateRoleContentFinishAndDoneEvents() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("hello", 2, 1) }
        )
        let req = OpenAIChatCompletionRequest(
            model: OpenAIModelIdentity.current,
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 16,
            stream: true
        )
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req))
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(response.contentType, "text/event-stream")
        let sse = String(decoding: response.body, as: UTF8.self)
        let events = sse.components(separatedBy: "\n\n").filter { !$0.isEmpty }
        guard events.count == 4 else {
            XCTFail("expected 4 SSE events, got \(events.count): \(events)")
            return
        }
        XCTAssertTrue(events[0].contains("\"role\":\"assistant\""))
        XCTAssertTrue(events[1].contains("\"content\":\"hello\""))
        XCTAssertTrue(events[2].contains("\"finish_reason\":\"stop\""))
        XCTAssertEqual(events[3], "data: [DONE]")
    }

    func testIncrementalGeneratorWritesEachSSEEventAsItArrives() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                try emit("hel")
                try emit("lo")
                return OpenAIGenerationResult(
                    text: "hello", promptTokens: 2, completionTokens: 2, finishReason: .stop
                )
            }
        )
        let req = OpenAIChatCompletionRequest(
            model: OpenAIModelIdentity.current,
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 16,
            stream: true,
            streamOptions: OpenAIStreamOptions(includeUsage: true)
        )
        var written: [String] = []
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req),
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) }
        )
        XCTAssertEqual(written.count, 6)
        XCTAssertTrue(written[0].contains("\"role\":\"assistant\""))
        XCTAssertTrue(written[1].contains("\"content\":\"hel\""))
        XCTAssertTrue(written[2].contains("\"content\":\"lo\""))
        XCTAssertTrue(written[3].contains("\"finish_reason\":\"stop\""))
        // `include_usage` adds a final chunk with an empty choices array.
        XCTAssertTrue(written[4].contains("\"choices\":[]"))
        XCTAssertTrue(written[4].contains("\"completion_tokens\":2"))
        XCTAssertEqual(written[5], "data: [DONE]\n\n")
        XCTAssertEqual(String(decoding: response.body, as: UTF8.self), written.joined())
        let ids = written.dropLast().compactMap { event -> String? in
            guard let data = event.dropFirst(6).data(using: .utf8),
                let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { return nil }
            return object["id"] as? String
        }
        XCTAssertEqual(Set(ids).count, 1)
    }

    func testInvalidTokenLimitsAndEmptyPromptsAreBoundedErrors() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 0, 0) }
        )
        for maxTokens in [0, -1, OpenAIClusterRouter.maxGenerationTokens + 1] {
            let req = OpenAICompletionRequest(
                model: OpenAIModelIdentity.current, prompt: "hello", maxTokens: maxTokens, stream: false
            )
            XCTAssertEqual(
                router.handle(
                    method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(req)
                ).statusCode, 400)
        }
        let empty = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "", maxTokens: 1, stream: false
        )
        XCTAssertEqual(
            router.handle(
                method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(empty)
            ).statusCode, 400)
    }

    func testCompletionStreamDeltaThenFailureTerminatesWithOneErrorAndDone() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                try emit("partial")
                throw OpenAIServerError.invalidRequest(String(repeating: "x", count: 10_000))
            }
        )
        let req = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "hello", maxTokens: 4, stream: true
        )
        var written: [String] = []
        let response = router.handle(
            method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(req),
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) }
        )
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(response.contentType, "text/event-stream")
        XCTAssertEqual(written.count, 3)
        guard written.count == 3 else { return }
        XCTAssertTrue(written[0].contains("\"text\":\"partial\""))
        XCTAssertTrue(written[1].contains("\"error\""))
        XCTAssertTrue(written[1].contains("\"type\":\"server_error\""))
        XCTAssertLessThan(written[1].count, 2_048)
        XCTAssertEqual(written.filter { $0.contains("\"error\"") }.count, 1)
        XCTAssertEqual(written[2], "data: [DONE]\n\n")
        XCTAssertEqual(String(decoding: response.body, as: UTF8.self), written.joined())
    }

    func testCompletionStreamFailureBeforeDeltaRemainsNormalHTTPError() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, _ in
                throw OpenAIServerError.invalidRequest("preflight failed")
            }
        )
        let req = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "hello", maxTokens: 4, stream: true
        )
        var written: [String] = []
        let response = router.handle(
            method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(req),
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) }
        )
        XCTAssertTrue(written.isEmpty)
        XCTAssertEqual(response.statusCode, 400)
        XCTAssertEqual(response.contentType, "application/json")
        XCTAssertTrue(String(decoding: response.body, as: UTF8.self).contains("preflight failed"))
    }

    func testGenerationFailuresReturnBoundedServerError() throws {
        let message = String(repeating: "x", count: 10_000)
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in throw OpenAIServerError.socketFailed(message, 1) }
        )
        let req = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "hello", maxTokens: 1, stream: false
        )
        let response = router.handle(
            method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(req)
        )
        XCTAssertEqual(response.statusCode, 500)
        XCTAssertLessThan(response.body.count, 2_048)
        XCTAssertFalse(String(decoding: response.body, as: UTF8.self).contains(message))
    }

    func testOversizedPayloadAndNotReadyAreRejected() {
        let router = OpenAIClusterRouter(
            readinessCheck: { false },
            generateText: { _, _ in ("", 0, 0) }
        )
        let big = Data(repeating: 65, count: OpenAIClusterRouter.maxRequestBytes + 1)
        XCTAssertEqual(router.handle(method: "POST", path: "/v1/completions", body: big).statusCode, 413)
        XCTAssertEqual(router.handle(method: "POST", path: "/v1/completions", body: Data("{}".utf8)).statusCode, 503)
    }

    func testHTTPServerLoopbackHealthAndModels() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
        defer { server.stop() }
        let exp = expectation(description: "accept")
        Thread.detachNewThread {
            try? server.acceptOne()
            exp.fulfill()
        }
        let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(server.port)/v1/models"))
        let data = try Data(contentsOf: url)
        wait(for: [exp], timeout: 5.0)
        let decoded = try JSONDecoder().decode(OpenAIModelList.self, from: data)
        XCTAssertEqual(decoded.data.first?.id, OpenAIModelIdentity.current)
    }

    func testHTTPServerCancelsGenerationWhenClientDisconnects() throws {
        let started = expectation(description: "generation started")
        let cancelled = expectation(description: "generation cancelled")
        let release = DispatchSemaphore(value: 0)
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                let cancellation = OpenAIGenerationCancellation.current
                XCTAssertNotNil(cancellation)
                cancellation?.setCancelHandler {
                    cancelled.fulfill()
                    release.signal()
                }
                started.fulfill()
                _ = release.wait(timeout: .now() + 5.0)
                return ("ok", 1, 1)
            }
        )
        let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
        defer { server.stop() }
        let accepted = expectation(description: "connection handled")
        Thread.detachNewThread {
            try? server.acceptOne()
            accepted.fulfill()
        }

        let client = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(client, 0)
        defer { Darwin.close(client) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = server.port.bigEndian
        XCTAssertEqual(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr), 1)
        let connected = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(client, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(connected, 0)

        let body = Data(
            "{\"model\":\"qwen3.8-flash-next\",\"prompt\":\"hi\",\"max_tokens\":4}".utf8)
        let header =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            + "Content-Type: application/json\r\nContent-Length: \(body.count)\r\n\r\n"
        let request = Data(header.utf8) + body
        try request.withUnsafeBytes { buffer in
            guard let base = buffer.baseAddress else { return }
            var sent = 0
            while sent < request.count {
                let written = Darwin.write(client, base.advanced(by: sent), request.count - sent)
                if written > 0 {
                    sent += written
                } else if written < 0, errno == EINTR {
                    continue
                } else {
                    throw OpenAIServerError.socketFailed("write", errno)
                }
            }
        }
        wait(for: [started], timeout: 5.0)
        _ = Darwin.shutdown(client, SHUT_RDWR)
        wait(for: [cancelled, accepted], timeout: 5.0)
    }

    func testSharedReaderRejectsInvalidLengthsAndStripsQuery() throws {
        for length in ["-1", "", "1\r\nContent-Length: 1", "999999999999999999999999"] {
            let header = Data("POST /v1/messages HTTP/1.1\r\nContent-Length: \(length)".utf8)
            XCTAssertThrowsError(try OpenAIHTTPRequest.bodyLength(header: header)) { error in
                XCTAssertEqual(error as? OpenAIHTTPRequestError, .invalidContentLength)
            }
        }
        let bytes = OpenAIClusterRouter.maxRequestBytes + 1
        let header = Data("POST /v1/messages HTTP/1.1\r\nContent-Length: \(bytes)".utf8)
        XCTAssertThrowsError(try OpenAIHTTPRequest.bodyLength(header: header)) { error in
            XCTAssertEqual(error as? OpenAIHTTPRequestError, .payloadTooLarge)
        }
        let request = try OpenAIHTTPRequest.parse(Data("GET /health?check=true HTTP/1.1\r\n\r\n".utf8))
        XCTAssertEqual(request.path, "/health")
    }

    func testEmptyExecutionResultThrows() throws {
        let box = ExecutionResultBox<Int>()
        XCTAssertThrowsError(try box.get())
        box.set(.success(7))
        XCTAssertEqual(try box.get(), 7)
    }

    func testMalformedContentLengthReturnsExplicit400() throws {
        let response = try serveRaw("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: nope\r\n\r\n{}")
        let header = String(decoding: response, as: UTF8.self)
        XCTAssertTrue(header.contains("HTTP/1.1 400"))
        XCTAssertTrue(header.contains("invalid Content-Length"))
    }

    func testChatCompletionSeparatesReasoningFromAnswer() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("<think>weigh options</think>\n\nHi there.", 4, 6) }
        )
        let req = OpenAIChatCompletionRequest(
            model: OpenAIModelIdentity.current,
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 8, stream: false
        )
        let object = try jsonObject(
            router.handle(
                method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req)))
        let message = try XCTUnwrap(
            (object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "Hi there.")
        XCTAssertEqual(message["reasoning_content"] as? String, "weigh options")
    }

    func testTextCompletionReturnsAnswerWithoutScratchpad() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("\n<think>plan</think>\n\nBody", 4, 6) }
        )
        let req = OpenAICompletionRequest(
            model: OpenAIModelIdentity.current, prompt: "go", maxTokens: 8, stream: false)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/completions", body: try JSONEncoder().encode(req)))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["text"] as? String, "Body")
        XCTAssertEqual(choice["reasoning_content"] as? String, "plan")
    }

    func testReasoningEffortAndEnableThinkingReachTheTemplate() throws {
        var captured: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                captured = options
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "reasoning_effort":"low","enable_thinking":false}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(captured?.reasoningEffort, "low")
        XCTAssertEqual(captured?.enableThinking, false)
    }

    func testChatTemplateKwargsOverrideTopLevelKnobs() throws {
        var captured: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                captured = options
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "enable_thinking":false,"chat_template_kwargs":{"enable_thinking":true,"custom":2}}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body).statusCode, 200)
        XCTAssertEqual(captured?.enableThinking, true)
        XCTAssertEqual(captured?.extra["custom"], ChatTemplateValue.int(2))
    }

    func testChatAcceptsDeveloperRole() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "p" },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
              {"role":"developer","content":"be careful"},
              {"role":"user","content":"hi"}
            ]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
    }

    func testChatMessageAcceptsReasoningAlias() throws {
        let body = Data(
            """
            {"role":"assistant","content":"","reasoning":"plan"}
            """.utf8)
        let message = try JSONDecoder().decode(OpenAIChatMessage.self, from: body)
        XCTAssertEqual(message.reasoningContent, "plan")
    }

    func testToolResultsFollowAssistantCallOrder() throws {
        var captured: [OpenAIChatMessage]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                captured = messages
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
              {"role":"user","content":"go"},
              {"role":"assistant","content":"","tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}},
                {"id":"call_2","type":"function","function":{"name":"g","arguments":"{}"}}
              ]},
              {"role":"tool","tool_call_id":"call_2","content":"second"},
              {"role":"tool","tool_call_id":"call_1","content":"first"}
            ]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let toolMessages = captured?.filter { $0.role == "tool" } ?? []
        XCTAssertEqual(toolMessages.map(\.toolCallID), ["call_1", "call_2"])
        XCTAssertEqual(toolMessages.map(\.content), ["first", "second"])
    }

    func testReasoningEffortOffIsAcceptedAsThinkingOff() throws {
        var captured: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                captured = options
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "reasoning_effort":"off"}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(
            try captured?.additionalContext()["enable_thinking"] as? Bool, false)
    }

    func testQwen4HighReasoningEffortIsAccepted() throws {
        var captured: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                captured = options
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "reasoning_effort":"high"}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(captured?.reasoningEffort, "high")
    }

    func testInvalidReasoningEffortIsRejected() throws {
        var formatted = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in
                formatted = true
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "reasoning_effort":"max"}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 400)
        XCTAssertFalse(formatted)
        XCTAssertTrue(
            String(decoding: response.body, as: UTF8.self).contains("reasoning_effort must be one of"))
    }

    func testStreamingChatEmitsReasoningBeforeAnswer() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                try emit("<think>step one</think>\n\nAnswer.")
                return OpenAIGenerationResult(
                    text: "<think>step one</think>\n\nAnswer.",
                    promptTokens: 3, completionTokens: 5, finishReason: .stop)
            }
        )
        let req = OpenAIChatCompletionRequest(
            model: OpenAIModelIdentity.current,
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 8, stream: true
        )
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req))
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: response.body, as: UTF8.self)
        XCTAssertFalse(stream.contains("<think>"))
        let reasoningIndex = try XCTUnwrap(stream.range(of: "\"reasoning_content\":\"step one\""))
        let contentIndex = try XCTUnwrap(stream.range(of: "\"content\":\"Answer.\""))
        XCTAssertLessThan(reasoningIndex.lowerBound, contentIndex.lowerBound)
        XCTAssertTrue(stream.hasSuffix("data: [DONE]\n\n"))
    }

    func testPriorReasoningIsDecodedAndPreservedByDefault() throws {
        var captured: [OpenAIChatMessage] = []
        var options: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, templateOptions in
                captured = messages
                options = templateOptions
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
              {"role":"user","content":"hi"},
              {"role":"assistant","content":"Answer.","reasoning_content":"why"},
              {"role":"user","content":"again"}]}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body).statusCode, 200)
        XCTAssertEqual(captured.count, 3)
        XCTAssertEqual(captured[1].reasoningContent, "why")
        XCTAssertEqual(options?.preserveThinking, true)
        XCTAssertEqual(
            try options?.additionalContext()["preserve_thinking"] as? Bool, true)
    }

    func testPreserveThinkingTopLevelReachesChatAndResponsesTemplates() throws {
        var chatOptions: ChatTemplateOptions?
        let chatRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                chatOptions = options
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let chatBody = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "preserve_thinking":false}
            """.utf8)
        XCTAssertEqual(
            chatRouter.handle(
                method: "POST", path: "/v1/chat/completions", body: chatBody
            ).statusCode, 200)
        XCTAssertEqual(chatOptions?.preserveThinking, false)
        XCTAssertEqual(
            try chatOptions?.additionalContext()["preserve_thinking"] as? Bool, false)

        var responsesOptions: ChatTemplateOptions?
        let responsesRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                responsesOptions = options
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let responsesBody = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","preserve_thinking":false}
            """.utf8)
        XCTAssertEqual(
            responsesRouter.handle(
                method: "POST", path: "/v1/responses", body: responsesBody
            ).statusCode, 200)
        XCTAssertEqual(responsesOptions?.preserveThinking, false)
    }

    func testPreserveThinkingTopLevelReachesAnthropicTemplate() throws {
        var captured: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                captured = options
                return "p"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"hi"}],"preserve_thinking":false}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/messages", body: body).statusCode, 200)
        XCTAssertEqual(captured?.preserveThinking, false)
    }

    func testTemplatedPromptThatPrefillsThinkStartsInReasoning() throws {
        // The Qwen chat template ends the assistant turn with `<think>\n`, so the
        // completion contains only the closing tag.
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateText: { _, _ in ("weigh options</think>\n\nAnswer.", 3, 6) }
        )
        let req = OpenAIChatCompletionRequest(
            model: OpenAIModelIdentity.current,
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 8, stream: false
        )
        let object = try jsonObject(
            router.handle(
                method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req)))
        let message = try XCTUnwrap(
            (object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "Answer.")
        XCTAssertEqual(message["reasoning_content"] as? String, "weigh options")
    }

    func testAnthropicMessagesDropPrefilledScratchpad() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateText: { _, _ in ("plan</think>\n\nAnswer.", 3, 6) }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages", body: body))
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        // The scratchpad is now surfaced as an Anthropic thinking block.
        XCTAssertEqual(content.count, 2)
        XCTAssertEqual(content.first?["type"] as? String, "thinking")
        XCTAssertEqual(content.first?["thinking"] as? String, "plan")
        XCTAssertEqual(content.last?["text"] as? String, "Answer.")
    }

    func testModelIDIsTheShortNameAndTheLegacyIDStaysAccepted() throws {
        XCTAssertEqual(OpenAIModelIdentity.current, "qwen3.8-flash-next")
        XCTAssertTrue(
            OpenAIModelIdentity.accepts("qwen3.8-flash-next", configured: OpenAIModelIdentity.current))
        XCTAssertTrue(
            OpenAIModelIdentity.accepts(
                "qwen3.8-flash-next-hybrid", configured: OpenAIModelIdentity.current))
        XCTAssertFalse(
            OpenAIModelIdentity.accepts("qwen3.8-flash-next-hybrid", configured: "custom"))
        XCTAssertFalse(
            OpenAIModelIdentity.accepts("gpt", configured: OpenAIModelIdentity.current))

        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data("{\"model\":\"qwen3.8-flash-next-hybrid\",\"prompt\":\"hi\"}".utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/completions", body: body))
        XCTAssertEqual(object["model"] as? String, "qwen3.8-flash-next")
    }

    func testSamplingDefaultsMatchTheModelCard() throws {
        let resolved = try OpenAIClusterRouter.resolveSampling(
            temperature: nil, topP: nil, topK: nil, seed: nil)
        XCTAssertEqual(resolved.temperature, 1.0)
        XCTAssertEqual(resolved.topP, 0.95)
        XCTAssertEqual(resolved.topK, 20)
        XCTAssertEqual(resolved.minP, 0.0)
        XCTAssertEqual(resolved.presencePenalty, 0.0)
        XCTAssertEqual(resolved.repetitionPenalty, 1.0)
        XCTAssertFalse(resolved.isGreedy)

        let explicit = try OpenAIClusterRouter.resolveSampling(
            temperature: 0.4, topP: 0.8, topK: 5, minP: 0.05,
            presencePenalty: 0.3, repetitionPenalty: 1.2, seed: 11)
        XCTAssertEqual(explicit.temperature, 0.4)
        XCTAssertEqual(explicit.topP, 0.8)
        XCTAssertEqual(explicit.topK, 5)
        XCTAssertEqual(explicit.minP, 0.05)
        XCTAssertEqual(explicit.presencePenalty, 0.3)
        XCTAssertEqual(explicit.repetitionPenalty, 1.2)
        XCTAssertEqual(explicit.seed, 11)

        let greedy = try OpenAIClusterRouter.resolveSampling(
            temperature: 0, topP: 1, topK: 0, seed: nil)
        XCTAssertTrue(greedy.isGreedy)
    }

    func testSamplingParametersReachTheDecoderAndBadValuesAreRejected() throws {
        var applied: [SamplingConfiguration] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            applySampling: { applied.append($0) },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","temperature":0.2,
             "top_p":0.7,"top_k":9,"seed":1234}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(applied.first?.temperature, 0.2)
        XCTAssertEqual(applied.first?.topP, 0.7)
        XCTAssertEqual(applied.first?.topK, 9)
        XCTAssertEqual(applied.first?.seed, 1234)
        XCTAssertEqual(applied.last, .greedy, "sampling must be cleared after the request")

        for bad in [
            "\"temperature\":-1", "\"top_p\":0", "\"top_p\":1.5", "\"top_k\":-2",
            "\"min_p\":1.5", "\"presence_penalty\":3", "\"repetition_penalty\":0"
        ] {
            let payload = Data("{\"model\":\"qwen3.8-flash-next\",\"prompt\":\"hi\",\(bad)}".utf8)
            let rejected = router.handle(
                method: "POST", path: "/v1/completions", body: payload)
            XCTAssertEqual(rejected.statusCode, 400, bad)
        }
    }

    func testModelsEndpointAdvertisesSamplingSupport() throws {
        let capabilities = OpenAIModelCapabilities(temperature: true, contextWindow: 1024)
        let router = OpenAIClusterRouter(
            modelCapabilities: capabilities,
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        let models = router.handle(method: "GET", path: "/v1/models", body: Data())
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: models.body) as? [String: Any])
        let model = try XCTUnwrap((object["data"] as? [[String: Any]])?.first)
        let flags = try XCTUnwrap(model["capabilities"] as? [String: Any])
        XCTAssertEqual(flags["temperature"] as? Bool, true)
    }

    func testMaxCompletionTokensIsPreferredOverMaxTokens() throws {
        var seen: [Int] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, maxTok in
                seen.append(maxTok)
                return ("ok", 1, 1)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","max_tokens":5,"max_completion_tokens":7}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/completions", body: body).statusCode, 200)
        XCTAssertEqual(seen, [7], "max_completion_tokens must win over max_tokens")
    }

    func testStopSequencesTruncateTheAnswer() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("hello world END trailing", 3, 8) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","stop":" END"}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/completions", body: body))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["text"] as? String, "hello world")
        XCTAssertEqual(choice["finish_reason"] as? String, "stop")
    }

    func testStopSequencesTruncateTheStreamWithoutLeakingTheSequence() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                try emit("hello wor")
                try emit("ld END and more")
                return OpenAIGenerationResult(
                    text: "hello world END and more", promptTokens: 3,
                    completionTokens: 8, finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","stream":true,"stop":" END"}
            """.utf8)
        var written: [String] = []
        _ = router.handle(
            method: "POST", path: "/v1/completions", body: body,
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) })
        let stream = written.joined()
        XCTAssertFalse(stream.contains("END"), "the stop sequence must never be emitted")
        // Content is split across frames, so join the decoded deltas.
        var text = ""
        for event in written {
            guard let data = event.dropFirst(6).data(using: .utf8),
                let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let choices = object["choices"] as? [[String: Any]],
                let first = choices.first
            else { continue }
            if let delta = first["text"] as? String { text += delta }
        }
        XCTAssertEqual(text, "hello world")
    }

    func testMultipleChoicesAreGeneratedAndIndexed() throws {
        var calls = 0
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                calls += 1
                return ("choice\(calls)", 1, 1)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","n":3,"temperature":0.5,"seed":9}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/completions", body: body))
        let choices = try XCTUnwrap(object["choices"] as? [[String: Any]])
        XCTAssertEqual(choices.count, 3)
        XCTAssertEqual(choices.map { $0["index"] as? Int }, [0, 1, 2])
        XCTAssertEqual(calls, 3)
    }

    func testFrequencyPenaltyAndLogitBiasReachTheSampler() throws {
        var applied: [SamplingConfiguration] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            applySampling: { applied.append($0) },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","temperature":1,
             "frequency_penalty":0.5,"logit_bias":{"42":-3.0}}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/completions", body: body).statusCode, 200)
        XCTAssertEqual(applied.first?.frequencyPenalty, 0.5)
        XCTAssertEqual(applied.first?.logitBias[42], -3.0)
    }

    func testStructuredOutputModesAreAccepted() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("```json\n{\"ok\":true}\n```", 1, 1) })
        let jsonMode = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "response_format":{"type":"json_object"}}
            """.utf8)
        let json = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: jsonMode))
        let jsonMessage = try XCTUnwrap(
            (json["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        XCTAssertEqual(jsonMessage["content"] as? String, "{\"ok\":true}")
        let schemaMode = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "response_format":{"type":"json_schema","json_schema":{
               "name":"Result","strict":true,
               "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
                 "required":["ok"],"additionalProperties":false}}}}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: schemaMode).statusCode,
            200)
        let textMode = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "response_format":{"type":"text"}}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: textMode).statusCode,
            200)
    }

    func testChatStructuredOutputArmsTokenConstraintAndClearsIt() throws {
        var constraints: [GenerationConstraint] = []
        var cleared = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("{\"ok\":true}", 1, 2) })
        router.applyConstraint = { constraint in
            if let constraint {
                constraints.append(constraint)
            } else {
                cleared = true
            }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "response_format":{"type":"json_schema","json_schema":{
               "name":"Result","strict":true,
               "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
                 "required":["ok"],"additionalProperties":false}}}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(constraints.count, 1)
        guard case .structuredOutput = constraints[0] else {
            return XCTFail("structured output did not arm a JSON grammar")
        }
        XCTAssertTrue(cleared)
    }

    func testModelLookupById() throws {
        let router = OpenAIClusterRouter(
            modelID: "custom-model",
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        let list = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: router.handle(method: "GET", path: "/v1/models", body: Data()).body
            ) as? [String: Any])
        let listedModel = try XCTUnwrap((list["data"] as? [[String: Any]])?.first)
        let found = router.handle(
            method: "GET", path: "/v1/models/custom-model", body: Data())
        XCTAssertEqual(found.statusCode, 200)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: found.body) as? [String: Any])
        XCTAssertEqual(object["id"] as? String, "custom-model")
        XCTAssertEqual(object["created"] as? Int, listedModel["created"] as? Int)
        XCTAssertTrue(object.keys.contains("shutdown_date"))
        XCTAssertEqual(
            router.handle(method: "GET", path: "/v1/models/nope", body: Data()).statusCode, 404)
    }

    func testAnthropicThinkingBlockAndUsageCounters() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateText: { _, _ in ("plan</think>\n\nAnswer.", 3, 6) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages", body: body))
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["type"] as? String, "thinking")
        XCTAssertEqual(content.first?["thinking"] as? String, "plan")
        XCTAssertEqual(content.last?["type"] as? String, "text")
        XCTAssertEqual(content.last?["text"] as? String, "Answer.")
        let usage = try XCTUnwrap(object["usage"] as? [String: Any])
        XCTAssertNotNil(usage["cache_creation_input_tokens"])
        XCTAssertNotNil(usage["cache_read_input_tokens"])
        XCTAssertTrue(usage.keys.contains("server_tool_use"))
    }

    func testAnthropicEffortAndThinkingConfigReachTheTemplate() throws {
        var seen: [ChatTemplateOptions] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seen.append(options)
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "output_config":{"effort":"high"},"thinking":{"type":"disabled"},
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/messages", body: body).statusCode, 200)
        XCTAssertEqual(seen.first?.reasoningEffort, "high", "high stays Qwen-4-shaped until the tokenizer template resolves it")
        XCTAssertEqual(seen.first?.enableThinking, false, "thinking.disabled turns the scratchpad off")
    }

    func testResponsesEchoesMetadataAndAcceptsStructuredText() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("{\"ok\":true}", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","metadata":{"trace":"abc"},
             "reasoning":{"effort":"low"}}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: body))
        XCTAssertEqual((object["metadata"] as? [String: String])?["trace"], "abc")
        let reasoning = try XCTUnwrap(object["reasoning"] as? [String: Any])
        XCTAssertEqual(reasoning["effort"] as? String, "low")

        let structured = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi",
             "text":{"format":{"type":"json_schema","name":"Result",
               "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
                 "required":["ok"]}}}}
            """.utf8)
        let structuredResponse = router.handle(
            method: "POST", path: "/v1/responses", body: structured)
        XCTAssertEqual(
            structuredResponse.statusCode, 200,
            String(decoding: structuredResponse.body, as: UTF8.self))
        let structuredObject = try XCTUnwrap(
            JSONSerialization.jsonObject(with: structuredResponse.body) as? [String: Any])
        let output = try XCTUnwrap(structuredObject["output"] as? [[String: Any]])
        let content = try XCTUnwrap(output.first?["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["text"] as? String, "{\"ok\":true}")
    }

    func testAnthropicStructuredOutputValidatesSchema() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("{\"ok\":true}", 3, 2) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"hi"}],
             "output_config":{"format":{"type":"json_schema",
               "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
                 "required":["ok"],"additionalProperties":false}}}}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["text"] as? String, "{\"ok\":true}")
    }

    func testStructuredOutputRejectsInvalidJSON() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("not json", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "response_format":{"type":"json_object"}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 500)
        XCTAssertTrue(
            String(decoding: response.body, as: UTF8.self).contains("structured output"))
    }

    func testChatToolCallsAreParsedIntoStructuredCalls() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"weather?"}],
             "tools":[{"type":"function","function":{"name":"get_weather",
               "description":"current weather","parameters":{"type":"object",
               "properties":{"city":{"type":"string"}},"required":["city"]}}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        let usage = try XCTUnwrap(object["usage"] as? [String: Any])
        XCTAssertEqual(usage["prompt_tokens"] as? Int, 3)
        XCTAssertEqual(usage["completion_tokens"] as? Int, 9)
        XCTAssertEqual(usage["total_tokens"] as? Int, 12)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.count, 1)
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "get_weather")
        XCTAssertEqual(function["arguments"] as? String, "{\"city\":\"Paris\"}")
    }

    func testStreamingToolCallsArriveInOneDeltaBeforeTheFinish() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                try emit("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>")
                return OpenAIGenerationResult(
                    text: "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
                    promptTokens: 3, completionTokens: 6, finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}
            """.utf8)
        var written: [String] = []
        _ = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body,
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) })
        let stream = written.joined()
        XCTAssertTrue(stream.contains("\"tool_calls\""), stream)
        XCTAssertTrue(stream.contains("\"finish_reason\":\"tool_calls\""), stream)
        XCTAssertFalse(stream.contains("<tool_call>"), "markup must not leak into content")
    }

    func testChatStreamsContentAndToolCallsAcrossChunks() throws {
        let before = "Before "
        let call = "<tool_call>\n<function=lookup>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>"
        let after = " after"
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _, emit in
                try emit(before)
                try emit(call)
                try emit(after)
                return OpenAIGenerationResult(
                    text: before + call + after, promptTokens: 3, completionTokens: 9,
                    finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"type":"function","function":{"name":"lookup",
               "parameters":{"type":"object","properties":{"limit":{"type":"integer"}}}}}]}
            """.utf8)
        var written = Data()
        _ = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body,
            streamEventWriter: { written.append($0) })
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"content\":\"Before \""), stream)
        XCTAssertTrue(stream.contains("tool_calls"), stream)
        XCTAssertTrue(stream.contains("\"arguments\":\"{\\\"limit\\\":3}\""), stream)
        XCTAssertTrue(stream.contains("\"content\":\" after\""), stream)
        XCTAssertFalse(stream.contains("<tool_call>"), stream)
        let beforeIndex = try XCTUnwrap(stream.range(of: "\"content\":\"Before \"")?.lowerBound)
        let toolIndex = try XCTUnwrap(stream.range(of: "\"tool_calls\"")?.lowerBound)
        XCTAssertLessThan(beforeIndex, toolIndex)
        XCTAssertTrue(stream.contains("\"finish_reason\":\"tool_calls\""), stream)
    }

    func testAnthropicToolsRenderAndReturnToolUseBlocks() throws {
        var seen: [ChatTemplateOptions] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seen.append(options)
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<tool_call>\n<function=lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"look it up"}],
             "tools":[{"name":"lookup","description":"search",
                       "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages", body: body))
        XCTAssertEqual(object["stop_reason"] as? String, "tool_use")
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        let toolUse = try XCTUnwrap(content.first { $0["type"] as? String == "tool_use" })
        XCTAssertEqual(toolUse["name"] as? String, "lookup")
        let input = try XCTUnwrap(toolUse["input"] as? [String: Any])
        XCTAssertEqual(input["q"] as? String, "swift")
        XCTAssertNotNil(seen.first?.tools, "tools must reach the template")
    }

    func testChatToolChoiceFiltersAndDirectsRequiredFunction() throws {
        var seenMessages: [OpenAIChatMessage] = []
        var seenTools: [SendableJSON]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                seenMessages = messages
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"weather?"}],
             "tool_choice":{"type":"function","function":{"name":"get_weather"}},
             "tools":[
               {"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}},
               {"type":"function","function":{"name":"other","parameters":{"type":"object"}}}
             ]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["get_weather"])
        let system = try XCTUnwrap(seenMessages.first)
        XCTAssertEqual(system.role, "system")
        XCTAssertTrue(system.content.contains("get_weather"), system.content)
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.count, 1)
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "get_weather")
    }

    func testChatToolChoiceRequiredKeepsToolsAndRejectsUnknownFunction() throws {
        var seenTools: [SendableJSON]?
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                seenMessages = messages
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("f>\n</function>\n</tool_call>", 3, 1) })
        let required = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "tool_choice":"required",
             "tools":[
               {"type":"function","function":{"name":"f","parameters":{"type":"object"}}},
               {"type":"function","function":{"name":"g","parameters":{"type":"object"}}}
             ]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: required))
        let requiredMessage = try XCTUnwrap(
            (object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        XCTAssertNotNil(requiredMessage["tool_calls"])
        XCTAssertEqual(seenTools?.count, 2)
        let system = try XCTUnwrap(seenMessages.first)
        XCTAssertEqual(system.role, "system")
        XCTAssertTrue(system.content.contains("must call one of the available tools"), system.content)

        let unknown = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "tool_choice":{"type":"function","function":{"name":"missing"}},
             "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: unknown).statusCode,
            400)
    }

    func testChatToolChoiceNoneSuppressesToolsAndParsing() throws {
        var seenTools: [SendableJSON]? = []
        let markup = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in (markup, 3, 9) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "tool_choice":"none",
             "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        XCTAssertNil(seenTools)
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertNil(message["tool_calls"])
        XCTAssertEqual(message["content"] as? String, markup)
    }

    func testChatParallelToolCallsFalseCapsReturnedCalls() throws {
        let markup = """
            <tool_call>
            <function=f>
            <parameter=a>
            1
            </parameter>
            </function>
            </tool_call>
            <tool_call>
            <function=g>
            <parameter=b>
            2
            </parameter>
            </function>
            </tool_call>
            """
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in (markup, 3, 9) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "parallel_tool_calls":false,
             "tools":[
               {"type":"function","function":{"name":"f","parameters":{"type":"object"}}},
               {"type":"function","function":{"name":"g","parameters":{"type":"object"}}}
             ]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.count, 1)
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "f")
    }

    func testResponsesFunctionToolsPreserveHistoryAndReturnFunctionCall() throws {
        var seenMessages: [OpenAIChatMessage] = []
        var seenTools: [SendableJSON]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                seenMessages = messages
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 5, 7)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":[
               {"type":"message","role":"user","content":"look it up"},
               {"type":"function_call","call_id":"call_1","name":"lookup",
                "arguments":"{\\"q\\":\\"swift\\"}"},
               {"type":"function_call_output","call_id":"call_1","output":"the result"}
             ],
             "tool_choice":{"type":"function","name":"lookup"},
             "tools":[{"type":"function","name":"lookup","description":"search",
               "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["lookup"])
        let system = try XCTUnwrap(seenMessages.first)
        XCTAssertEqual(system.role, "system")
        XCTAssertTrue(system.content.contains("lookup"), system.content)
        let assistant = try XCTUnwrap(
            seenMessages.first { $0.role == "assistant" && $0.toolCalls != nil })
        let call = try XCTUnwrap(assistant.toolCalls?.first?.objectValue)
        let function = try XCTUnwrap(call["function"]?.objectValue)
        XCTAssertEqual(function["name"]?.stringValue, "lookup")
        let arguments = try XCTUnwrap(function["arguments"]?.objectValue)
        XCTAssertEqual(arguments["q"]?.stringValue, "swift")
        let toolMessage = try XCTUnwrap(seenMessages.first { $0.role == "tool" })
        XCTAssertEqual(toolMessage.toolCallID, "call_1")
        XCTAssertEqual(toolMessage.content, "the result")
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        XCTAssertEqual(output.count, 1)
        let functionCall = try XCTUnwrap(output.first)
        XCTAssertEqual(functionCall["type"] as? String, "function_call")
        XCTAssertEqual(functionCall["name"] as? String, "lookup")
        XCTAssertEqual(functionCall["arguments"] as? String, "{\"q\":\"swift\"}")
        XCTAssertTrue((functionCall["call_id"] as? String)?.hasPrefix("call_") ?? false)
    }

    func testResponsesStreamsFunctionCallEvents() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _ in
                ("<tool_call>\n<function=lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"look it up","stream":true,
             "tools":[{"type":"function","name":"lookup","description":"search",
               "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        var written = Data()
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("response.function_call_arguments.delta"), stream)
        XCTAssertTrue(stream.contains("response.function_call_arguments.done"), stream)
        XCTAssertTrue(stream.contains("\"type\":\"function_call\""), stream)
        XCTAssertTrue(stream.contains("response.output_item.done"), stream)
        XCTAssertTrue(stream.contains("response.completed"), stream)
        XCTAssertFalse(stream.contains("response.output_text.delta"), stream)
    }

    func testAnthropicHistoryPreservesThinkingToolUseAndToolResult() throws {
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                seenMessages = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("done", 3, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[
               {"role":"user","content":"look it up"},
               {"role":"assistant","content":[
                 {"type":"thinking","thinking":"plan"},
                 {"type":"text","text":"checking"},
                 {"type":"tool_use","id":"toolu_1","name":"lookup",
                  "input":{"q":"swift"}}
               ]},
               {"role":"user","content":[
                 {"type":"tool_result","tool_use_id":"toolu_1",
                  "content":[{"type":"text","text":"the result"}]}
               ]}
             ],
             "tools":[{"name":"lookup","description":"search",
               "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let assistant = try XCTUnwrap(
            seenMessages.first { $0.role == "assistant" && $0.toolCalls != nil })
        XCTAssertEqual(assistant.reasoningContent, "plan")
        XCTAssertEqual(assistant.content, "checking")
        let call = try XCTUnwrap(assistant.toolCalls?.first?.objectValue)
        let function = try XCTUnwrap(call["function"]?.objectValue)
        XCTAssertEqual(function["name"]?.stringValue, "lookup")
        let arguments = try XCTUnwrap(function["arguments"]?.objectValue)
        XCTAssertEqual(arguments["q"]?.stringValue, "swift")
        let toolMessage = try XCTUnwrap(seenMessages.first { $0.role == "tool" })
        XCTAssertEqual(toolMessage.toolCallID, "toolu_1")
        XCTAssertEqual(toolMessage.content, "the result")
    }

    func testAnthropicToolChoiceFiltersAndDisablesParallel() throws {
        var seenTools: [SendableJSON]?
        var seenMessages: [OpenAIChatMessage] = []
        let markup = """
            <parameter=q>
            1
            </parameter>
            </function>
            </tool_call>
            <tool_call>
            <function=lookup>
            <parameter=q>
            2
            </parameter>
            </function>
            </tool_call>
            """
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                seenMessages = messages
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in (markup, 3, 9) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"look it up"}],
             "tool_choice":{"type":"tool","name":"lookup","disable_parallel_tool_use":true},
             "tools":[
               {"name":"lookup","description":"search",
                "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}},
               {"name":"other","description":"other",
                "input_schema":{"type":"object"}}
             ]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["lookup"])
        let system = try XCTUnwrap(seenMessages.first)
        XCTAssertEqual(system.role, "system")
        XCTAssertTrue(system.content.contains("lookup"), system.content)
        XCTAssertTrue(system.content.contains("more than one"), system.content)
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        let toolUses = content.filter { $0["type"] as? String == "tool_use" }
        XCTAssertEqual(toolUses.count, 1)
    }

    func testChatLegacyFunctionsReturnLegacyFunctionCall() throws {
        var seenTools: [SendableJSON]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<tool_call>\n<function=lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"look it up"}],
             "function_call":"auto",
             "functions":[{"name":"lookup","description":"search",
               "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["lookup"])
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "function_call")
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertNil(message["tool_calls"])
        let functionCall = try XCTUnwrap(message["function_call"] as? [String: Any])
        XCTAssertEqual(functionCall["name"] as? String, "lookup")
        XCTAssertEqual(functionCall["arguments"] as? String, "{\"q\":\"swift\"}")
    }

    func testChatLegacyFunctionHistoryBecomesToolHistory() throws {
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                seenMessages = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("done", 3, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
               {"role":"user","content":"look it up"},
               {"role":"assistant","function_call":{"name":"lookup",
                 "arguments":"{\\"q\\":\\"swift\\"}"}},
               {"role":"function","name":"lookup","content":"the result"}
             ],
             "function_call":"auto",
             "functions":[{"name":"lookup","description":"search",
               "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertTrue(seenMessages.allSatisfy { $0.role != "function" })
        let assistant = try XCTUnwrap(
            seenMessages.first { $0.role == "assistant" && $0.toolCalls != nil })
        let call = try XCTUnwrap(assistant.toolCalls?.first?.objectValue)
        let id = try XCTUnwrap(call["id"]?.stringValue)
        let function = try XCTUnwrap(call["function"]?.objectValue)
        XCTAssertEqual(function["name"]?.stringValue, "lookup")
        let arguments = try XCTUnwrap(function["arguments"]?.objectValue)
        XCTAssertEqual(arguments["q"]?.stringValue, "swift")
        let tool = try XCTUnwrap(seenMessages.first { $0.role == "tool" })
        XCTAssertEqual(tool.toolCallID, id)
        XCTAssertEqual(tool.content, "the result")
    }

    func testChatLegacyFunctionStreamingUsesFunctionCallDelta() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _ in
                ("<tool_call>\n<function=lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","stream":true,
             "messages":[{"role":"user","content":"look it up"}],
             "function_call":"auto",
             "functions":[{"name":"lookup","description":"search",
               "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        var written = Data()
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"function_call\""), stream)
        XCTAssertTrue(stream.contains("\"finish_reason\":\"function_call\""), stream)
        XCTAssertFalse(stream.contains("\"tool_calls\""), stream)
        XCTAssertFalse(stream.contains("<tool_call>"), stream)
    }

    func testChatToolArgumentsUseSchemaTypes() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _ in
                ("lookup>\n<parameter=limit>\n3\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"look it up"}],
             "tools":[{"type":"function","function":{"name":"lookup","parameters":{
               "type":"object","properties":{"limit":{"type":"integer"},
               "dry_run":{"type":"boolean"}}}}}],"tool_choice":"required"}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        let arguments = try XCTUnwrap(function["arguments"] as? String)
        XCTAssertEqual(arguments, "{\"dry_run\":false,\"limit\":3}")
    }

    func testChatAllowedToolsChoicePreservesListAndDirects() throws {
        var seenTools: [SendableJSON]?
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                seenTools = options.tools
                seenMessages = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { prompt, _ in
                if prompt.hasSuffix("<tool_call>\n<function=f>\n") {
                    return ("</function>\n</tool_call>", 3, 1)
                }
                return ("<tool_call>\n<function=f>\n</function>\n</tool_call>", 3, 1)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[
               {"type":"function","name":"f"},{"type":"function","name":"g"}]},
             "tools":[
               {"type":"function","function":{"name":"f","parameters":{"type":"object"}}},
               {"type":"function","function":{"name":"g","parameters":{"type":"object"}}},
               {"type":"function","function":{"name":"h","parameters":{"type":"object"}}}
             ]}
            """.utf8)
        _ = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["f", "g", "h"])
        let system = try XCTUnwrap(seenMessages.first)
        XCTAssertTrue(system.content.contains("Only the following tools may be called"), system.content)
        let required = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "tool_choice":{"type":"allowed_tools","mode":"required","tools":[
               {"type":"function","name":"f"}]},
             "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: required))
        XCTAssertNotNil(object["choices"])
        let requiredSystem = try XCTUnwrap(seenMessages.first)
        XCTAssertTrue(
            requiredSystem.content.contains("must call one of the available tools"),
            requiredSystem.content)
    }

    func testResponsesCustomToolReturnsCustomToolCall() throws {
        var seenTools: [SendableJSON]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<parameter=input>\nprint(\"hi\")\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"run it",
             "tool_choice":{"type":"custom","name":"code_exec"},
             "tools":[{"type":"custom","name":"code_exec",
               "description":"Executes arbitrary Python code."}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["code_exec"])
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        XCTAssertEqual(output.count, 1)
        let item = try XCTUnwrap(output.first)
        XCTAssertEqual(item["type"] as? String, "custom_tool_call")
        XCTAssertEqual(item["name"] as? String, "code_exec")
        XCTAssertEqual(item["input"] as? String, "print(\"hi\")")
        XCTAssertTrue((item["call_id"] as? String)?.hasPrefix("call_") ?? false)
    }

    func testResponsesCustomToolStreamsInputEvents() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _ in
                ("<tool_call>\n<function=code_exec>\n<parameter=input>\nprint(\"hi\")\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"run it","stream":true,
             "tools":[{"type":"custom","name":"code_exec",
               "description":"Executes arbitrary Python code."}]}
            """.utf8)
        var written = Data()
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("response.custom_tool_call_input.delta"), stream)
        XCTAssertTrue(stream.contains("response.custom_tool_call_input.done"), stream)
        XCTAssertTrue(stream.contains("\"type\":\"custom_tool_call\""), stream)
        XCTAssertTrue(stream.contains("response.completed"), stream)
    }

    func testResponsesCustomToolHistoryIsNormalized() throws {
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                seenMessages = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("done", 3, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":[
               {"role":"user","content":"run it"},
               {"type":"custom_tool_call","call_id":"call_1","name":"code_exec",
                "input":"print(1)"},
               {"type":"custom_tool_call_output","call_id":"call_1","output":"ok"}
             ],
             "tools":[{"type":"custom","name":"code_exec","description":"Executes code."}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let assistant = try XCTUnwrap(
            seenMessages.first { $0.role == "assistant" && $0.toolCalls != nil })
        let call = try XCTUnwrap(assistant.toolCalls?.first?.objectValue)
        let function = try XCTUnwrap(call["function"]?.objectValue)
        XCTAssertEqual(function["name"]?.stringValue, "code_exec")
        let arguments = try XCTUnwrap(function["arguments"]?.objectValue)
        XCTAssertEqual(arguments["input"]?.stringValue, "print(1)")
        let tool = try XCTUnwrap(seenMessages.first { $0.role == "tool" })
        XCTAssertEqual(tool.toolCallID, "call_1")
        XCTAssertEqual(tool.content, "ok")
    }

    func testResponsesMaxToolCallsCapsReturnedCalls() throws {
        let markup = """
            <tool_call>
            <function=f>
            <parameter=a>
            1
            </parameter>
            </function>
            </tool_call>
            <tool_call>
            <function=f>
            <parameter=a>
            2
            </parameter>
            </function>
            </tool_call>
            """
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in (markup, 3, 9) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","max_tool_calls":1,
             "tools":[{"type":"function","name":"f","parameters":{"type":"object"}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: body))
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        XCTAssertEqual(output.filter { $0["type"] as? String == "function_call" }.count, 1)
    }

    func testAnthropicCountTokensUsesRenderedToolPrompt() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                let tools = (options.tools ?? []).compactMap { ToolChoicePlan.name(of: $0) }
                    .joined(separator: ",")
                let text = messages.map(\.content).joined(separator: "|")
                return "tools:" + tools + "|messages:" + text
            },
            generateText: { _, _ in ("ok", 1, 1) })
        let plain = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
              {"role":"user","content":"hello"}
            ]}
            """.utf8)
        let tooled = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
               {"role":"user","content":"look it up"},
               {"role":"assistant","content":[
                 {"type":"text","text":"checking"},
                 {"type":"tool_use","id":"toolu_1","name":"lookup",
                  "input":{"q":"swift"}}
               ]},
               {"role":"user","content":[
                 {"type":"tool_result","tool_use_id":"toolu_1","content":"the result"}
               ]}
             ],
             "tools":[{"name":"lookup","description":"search",
               "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}],
             "tool_choice":"auto"}
            """.utf8)
        let plainObject = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages/count_tokens", body: plain))
        let tooledObject = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages/count_tokens", body: tooled))
        XCTAssertGreaterThan(
            tooledObject["input_tokens"] as? Int ?? 0,
            plainObject["input_tokens"] as? Int ?? 0)
    }

    func testChatCustomToolReturnsCustomToolCall() throws {
        var seenTools: [SendableJSON]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<parameter=input>\nprint(\"hi\")\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"run it"}],
             "tool_choice":{"type":"custom","custom":{"name":"code_exec"}},
             "tools":[{"type":"custom","custom":{"name":"code_exec",
               "description":"Executes arbitrary Python code."}}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        XCTAssertEqual(
            seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? [], ["code_exec"])
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        let call = try XCTUnwrap(calls.first)
        XCTAssertEqual(call["type"] as? String, "custom")
        let custom = try XCTUnwrap(call["custom"] as? [String: Any])
        XCTAssertEqual(custom["name"] as? String, "code_exec")
        XCTAssertEqual(custom["input"] as? String, "print(\"hi\")")
        XCTAssertNil(call["function"])
    }

    func testChatCustomToolStreamsAndHistoryIsNormalized() throws {
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                seenMessages = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<tool_call>\n<function=code_exec>\n<parameter=input>\nprint(\"hi\")\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let history = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[
               {"role":"user","content":"run it"},
               {"role":"assistant","tool_calls":[
                 {"id":"call_1","type":"custom",
                  "custom":{"name":"code_exec","input":"print(1)"}}]},
               {"role":"tool","tool_call_id":"call_1","content":"ok"}
             ],
             "tools":[{"type":"custom","custom":{"name":"code_exec",
               "description":"Executes arbitrary Python code."}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: history)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertTrue(seenMessages.allSatisfy { $0.role != "function" })
        let assistant = try XCTUnwrap(seenMessages.first { $0.role == "assistant" && $0.toolCalls != nil })
        let call = try XCTUnwrap(assistant.toolCalls?.first?.objectValue)
        XCTAssertEqual(call["id"]?.stringValue, "call_1")
        XCTAssertEqual(call["type"]?.stringValue, "function")
        let function = try XCTUnwrap(call["function"]?.objectValue)
        XCTAssertEqual(function["name"]?.stringValue, "code_exec")
        let arguments = try XCTUnwrap(function["arguments"]?.objectValue)
        XCTAssertEqual(arguments["input"]?.stringValue, "print(1)")

        var written = Data()
        let streaming = Data(
            """
            {"model":"qwen3.8-flash-next","stream":true,
             "messages":[{"role":"user","content":"run it"}],
             "tools":[{"type":"custom","custom":{"name":"code_exec",
               "description":"Executes arbitrary Python code."}}]}
            """.utf8)
        _ = router.handle(
            method: "POST", path: "/v1/chat/completions", body: streaming,
            streamEventWriter: { written.append($0) })
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"type\":\"custom\""), stream)
        XCTAssertTrue(stream.contains("\"custom\":"), stream)
        XCTAssertTrue(stream.contains("\"input\":\"print(\\\"hi\\\")\""), stream)
        XCTAssertTrue(stream.contains("\"finish_reason\":\"tool_calls\""), stream)
    }

    func testResponsesPreviousResponseIDCarriesConversationButNotInstructions() throws {
        var captured: [[OpenAIChatMessage]] = []
        var calls = 0
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                captured.append(messages)
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                calls += 1
                return calls == 1 ? ("first answer", 3, 2) : ("second answer", 5, 2)
            })
        let firstBody = Data(
            """
            {"model":"qwen3.8-flash-next","instructions":"be brief","input":"hello"}
            """.utf8)
        let first = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: firstBody))
        let firstID = try XCTUnwrap(first["id"] as? String)
        XCTAssertEqual(
            (first["output"] as? [[String: Any]])?.first?["content"]
                .flatMap { ($0 as? [[String: Any]])?.first?["text"] as? String },
            "first answer")

        let secondBody = Data(
            """
            {"model":"qwen3.8-flash-next","previous_response_id":"\(firstID)",
             "instructions":"be exact","input":"follow up"}
            """.utf8)
        let second = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: secondBody))
        let secondOutput = try XCTUnwrap(second["output"] as? [[String: Any]])
        let secondMessage = try XCTUnwrap(secondOutput.first?["content"] as? [[String: Any]])
        XCTAssertEqual(secondMessage.first?["text"] as? String, "second answer")
        let secondMessages = try XCTUnwrap(captured.last)
        XCTAssertEqual(secondMessages.map(\.role), ["system", "user", "assistant", "user"])
        XCTAssertEqual(secondMessages[0].content, "be exact")
        XCTAssertFalse(secondMessages[0].content.contains("be brief"))
        XCTAssertEqual(secondMessages[1].content, "hello")
        XCTAssertEqual(secondMessages[2].content, "first answer")
        XCTAssertEqual(secondMessages[3].content, "follow up")
    }

    func testResponsesPreviousResponseIDCarriesToolCallAndResult() throws {
        var captured: [[OpenAIChatMessage]] = []
        var calls = 0
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                captured.append(messages)
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                calls += 1
                if calls == 1 {
                    return
                        ("<tool_call>\n<function=lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 3, 9)
                }
                return ("done", 5, 2)
            })
        let tools = """
            [{"type":"function","name":"lookup","description":"search",
              "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]
            """
        let firstBody = Data(
            """
            {"model":"qwen3.8-flash-next","input":"look it up","tools":\(tools)}
            """.utf8)
        let first = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: firstBody))
        let firstID = try XCTUnwrap(first["id"] as? String)
        let firstOutput = try XCTUnwrap(first["output"] as? [[String: Any]])
        let call = try XCTUnwrap(
            firstOutput.first { $0["type"] as? String == "function_call" })
        let callID = try XCTUnwrap(call["call_id"] as? String)

        let secondBody = Data(
            """
            {"model":"qwen3.8-flash-next","previous_response_id":"\(firstID)",
             "input":[{"type":"function_call_output","call_id":"\(callID)",
               "output":"result"}],"tools":\(tools)}
            """.utf8)
        let second = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: secondBody))
        XCTAssertEqual(second["status"] as? String, "completed")
        let secondMessages = try XCTUnwrap(captured.last)
        XCTAssertEqual(secondMessages.map(\.role), ["user", "assistant", "tool"])
        let assistant = secondMessages[1]
        let storedCall = try XCTUnwrap(assistant.toolCalls?.first?.objectValue)
        XCTAssertEqual(storedCall["id"]?.stringValue, callID)
        let tool = secondMessages[2]
        XCTAssertEqual(tool.toolCallID, callID)
        XCTAssertEqual(tool.content, "result")
    }

    func testResponsesStoreFalseAndUnknownPreviousIDAreRejected() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        let unStored = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hello","store":false}
            """.utf8)
        let first = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: unStored))
        let id = try XCTUnwrap(first["id"] as? String)
        let next = Data(
            """
            {"model":"qwen3.8-flash-next","previous_response_id":"\(id)","input":"again"}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/responses", body: next)
        XCTAssertEqual(response.statusCode, 400)
        XCTAssertTrue(String(decoding: response.body, as: UTF8.self).contains("previous_response_not_found"))
        let unknown = Data(
            """
            {"model":"qwen3.8-flash-next","previous_response_id":"resp_missing","input":"again"}
            """.utf8)
        let missing = router.handle(method: "POST", path: "/v1/responses", body: unknown)
        XCTAssertEqual(missing.statusCode, 400)
        XCTAssertTrue(String(decoding: missing.body, as: UTF8.self).contains("previous_response_not_found"))
    }

    func testAnthropicThinkingSignatureAndRedactedHistory() throws {
        var seen: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                seen = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("ok", 3, 1) })
        let signature = AnthropicThinkingSignature.sign("plan")
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,"messages":[
               {"role":"user","content":"look"},
               {"role":"assistant","content":[
                 {"type":"thinking","thinking":"plan","signature":"\(signature)"},
                 {"type":"redacted_thinking","data":"opaque"},
                 {"type":"text","text":"answer"}
               ]},
               {"role":"user","content":"continue"}
             ]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let assistant = try XCTUnwrap(seen.first { $0.role == "assistant" })
        XCTAssertEqual(assistant.content, "answer")
        XCTAssertEqual(assistant.reasoningContent, "plan\n\n[redacted_thinking]")

        let tampered = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,"messages":[
               {"role":"user","content":"look"},
               {"role":"assistant","content":[
                 {"type":"thinking","thinking":"plan","signature":"\(signature)x"}
               ]},
               {"role":"user","content":"continue"}
             ]}
            """.utf8)
        let rejected = router.handle(method: "POST", path: "/v1/messages", body: tampered)
        XCTAssertEqual(rejected.statusCode, 400)
        XCTAssertTrue(String(decoding: rejected.body, as: UTF8.self).contains("thinking signature"))
    }

    func testAnthropicResponseThinkingIsSigned() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateText: { _, _ in ("plan</think>\n\nAnswer.", 3, 6) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/messages", body: body))
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        let thinking = try XCTUnwrap(content.first { $0["type"] as? String == "thinking" })
        XCTAssertEqual(thinking["thinking"] as? String, "plan")
        XCTAssertEqual(
            thinking["signature"] as? String, AnthropicThinkingSignature.sign("plan"))
        XCTAssertNotEqual(thinking["signature"] as? String, "")
    }

    func testStructuredOutputStreamsCanonicalJSON() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("```json\n{\"ok\":true}\n```", 2, 2) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "response_format":{"type":"json_object"}}
            """.utf8)
        var written = Data()
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"content\":\"{\\\"ok\\\":true}\""), stream)
        XCTAssertFalse(stream.contains("```"), stream)
        XCTAssertTrue(stream.contains("\"finish_reason\":\"stop\""), stream)
    }

    func testForcedToolChoiceUsesAssistantPrefill() throws {
        var seenPrompt = ""
        var seenOptions: ChatTemplateOptions?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenOptions = options
                return "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            },
            generateText: { prompt, _ in
                seenPrompt = prompt
                return
                    ("<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"weather?"}],
             "tool_choice":{"type":"function","function":{"name":"get_weather"}},
             "tools":[{"type":"function","function":{"name":"get_weather",
               "parameters":{"type":"object"}}}]}
            """.utf8)
        _ = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        XCTAssertTrue(
            seenPrompt.hasSuffix("<tool_call>\n<function=get_weather>\n"), seenPrompt)
        XCTAssertEqual(seenOptions?.enableThinking, false)
    }

    func testChatLogprobsAreReturnedInTheContentArray() throws {
        var applied: [SamplingConfiguration] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            applySampling: { applied.append($0) },
            generateText: { _, _, _ in
                OpenAIGenerationResult(
                    text: "hi", promptTokens: 2, completionTokens: 1, finishReason: .stop,
                    tokenLogprobs: [
                        OpenAITokenLogprob(
                            token: "hi", logprob: -0.25,
                            top: [
                                OpenAITopLogprob(token: "hi", logprob: -0.25),
                                OpenAITopLogprob(token: "yo", logprob: -1.5)
                            ])
                    ])
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "logprobs":true,"top_logprobs":2}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/chat/completions", body: body))
        let message = try XCTUnwrap(
            (object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        let logprobs = try XCTUnwrap(message["logprobs"] as? [String: Any])
        let content = try XCTUnwrap(logprobs["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["token"] as? String, "hi")
        XCTAssertEqual(content.first?["logprob"] as? Double, -0.25)
        XCTAssertEqual((content.first?["bytes"] as? [Int])?.count, 2)
        XCTAssertEqual((content.first?["top_logprobs"] as? [[String: Any]])?.count, 2)
        XCTAssertEqual(applied.first?.captureLogprobs, true)
        XCTAssertEqual(applied.first?.topLogprobs, 2)
    }

    func testStreamingLogprobsAreEmittedInDeltaChunks() throws {
        var applied: [SamplingConfiguration] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            applySampling: { applied.append($0) },
            generateTextWithEvents: { _, _, _, emit in
                let logprob = OpenAITokenLogprob(
                    token: "hi", logprob: -0.25,
                    top: [
                        OpenAITopLogprob(token: "hi", logprob: -0.25),
                        OpenAITopLogprob(token: "yo", logprob: -1.5)
                    ])
                try emit(OpenAIGeneratedDelta(text: "hi", logprob: logprob))
                return OpenAIGenerationResult(
                    text: "hi", promptTokens: 2, completionTokens: 1, finishReason: .stop,
                    tokenLogprobs: [logprob])
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "stream":true,"logprobs":true,"top_logprobs":2}
            """.utf8)
        var written = Data()
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"logprobs\":{\"content\""), stream)
        XCTAssertTrue(stream.contains("\"token\":\"hi\""), stream)
        XCTAssertTrue(stream.contains("\"logprob\":-0.25"), stream)
        XCTAssertEqual(applied.first?.captureLogprobs, true)
        XCTAssertEqual(applied.first?.topLogprobs, 2)
    }

    func testStreamingCompletionLogprobsAreEmitted() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateTextWithEvents: { _, _, _, emit in
                let logprob = OpenAITokenLogprob(token: "hi", logprob: -0.5, top: [])
                try emit(OpenAIGeneratedDelta(text: "hi", logprob: logprob))
                return OpenAIGenerationResult(
                    text: "hi", promptTokens: 2, completionTokens: 1, finishReason: .stop)
            })
        let body = Data(
            #"{"model":"qwen3.8-flash-next","prompt":"hi","stream":true,"logprobs":1}"#.utf8)
        var written = Data()
        let response = router.handle(
            method: "POST", path: "/v1/completions", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"logprobs\":{\"tokens\":"), stream)
        XCTAssertTrue(stream.contains("\"token_logprobs\":[-0.5]"), stream)
    }

    func testCompletionsLogprobsUseTheLegacyShape() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, _ in
                OpenAIGenerationResult(
                    text: "hello world", promptTokens: 1, completionTokens: 2, finishReason: .stop,
                    tokenLogprobs: [
                        OpenAITokenLogprob(token: "hello", logprob: -0.5, top: []),
                        OpenAITokenLogprob(token: " world", logprob: -0.25, top: [])
                    ])
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","prompt":"hi","logprobs":2}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/completions", body: body))
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        let logprobs = try XCTUnwrap(choice["logprobs"] as? [String: Any])
        XCTAssertEqual(logprobs["tokens"] as? [String], ["hello", " world"])
        XCTAssertEqual(logprobs["token_logprobs"] as? [Double], [-0.5, -0.25])
        XCTAssertEqual(logprobs["text_offset"] as? [Int], [0, 5])
    }

    func testAnthropicStreamingEmitsToolUseBlocksWithoutRawTagsAndRespectsReadiness() throws {
        var isReady = false
        let router = OpenAIClusterRouter(
            readinessCheck: { isReady },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateText: { _, _ in
                (
                    "plan</think>\n\nChecking.\n<tool_call>\n<function=lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>",
                    3, 9
                )
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"look it up"}],
             "tools":[{"name":"lookup","description":"search",
                       "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]}
            """.utf8)
        XCTAssertEqual(router.handle(method: "POST", path: "/v1/messages", body: body).statusCode, 503)
        let responsesNotReady = Data(#"{"model":"qwen3.8-flash-next","input":"hi"}"#.utf8)
        XCTAssertEqual(router.handle(method: "POST", path: "/v1/responses", body: responsesNotReady).statusCode, 503)

        isReady = true
        let response = router.handle(method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(response.contentType, "text/event-stream")
        let stream = String(decoding: response.body, as: UTF8.self)
        XCTAssertFalse(stream.contains("<tool_call>"), "raw tool_call XML must not leak into text_delta")
        XCTAssertTrue(stream.contains("\"thinking_delta\""), stream)
        XCTAssertTrue(stream.contains("\"type\":\"tool_use\""), stream)
        XCTAssertTrue(stream.contains("\"input_json_delta\""), stream)
        XCTAssertTrue(stream.contains("\"stop_reason\":\"tool_use\""), stream)
    }

    func testProtocolAdaptersInlineMediaMarkersInsideTheUserTurn() throws {
        var capturedPrompts: [String] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { prompt, _, _, _ in
                capturedPrompts.append(prompt)
                return OpenAIGenerationResult(text: "ok", promptTokens: 4, completionTokens: 1, finishReason: .stop)
            })
        let image = Data([0xFF, 0xD8, 0xFF, 0xD9]).base64EncodedString()
        let responsesBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_output_tokens":8,
             "input":[{"type":"message","role":"user","content":[
               {"type":"input_text","text":"before "},
               {"type":"input_image","image_url":"data:image/jpeg;base64,\(image)"},
               {"type":"input_text","text":" after"}]}]}
            """.utf8)
        XCTAssertEqual(router.handle(method: "POST", path: "/v1/responses", body: responsesBody).statusCode, 200)
        XCTAssertEqual(
            capturedPrompts.last,
            "<|im_start|>user\nbefore <|vision_start|><|image_pad|><|vision_end|> after<|im_end|>\n<|im_start|>assistant\n")

        let anthropicBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[{"role":"user","content":[
               {"type":"text","text":"see "},
               {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"\(image)"}},
               {"type":"text","text":" now"}]}]}
            """.utf8)
        XCTAssertEqual(router.handle(method: "POST", path: "/v1/messages", body: anthropicBody).statusCode, 200)
        XCTAssertEqual(
            capturedPrompts.last,
            "<|im_start|>user\nsee <|vision_start|><|image_pad|><|vision_end|> now<|im_end|>\n<|im_start|>assistant\n")
    }

    func testOversizedLogitBiasMapIsRejectedCleanly() {
        var entries: [String] = []
        for idx in 0...(ServeCommand.maxControlLogitBiasEntries) {
            entries.append("\"\(idx)\":1.0")
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            "{\"model\":\"qwen3.8-flash-next\",\"prompt\":\"hi\",\"logit_bias\":{\(entries.joined(separator: ","))}}".utf8)
        let response = router.handle(method: "POST", path: "/v1/completions", body: body)
        XCTAssertEqual(response.statusCode, 400)
        XCTAssertTrue(String(decoding: response.body, as: UTF8.self).contains("logit_bias accepts at most"))
    }

    func testResponsesStreamsReasoningAndTextBeforeGenerationReturns() throws {
        var written = Data()
        var sawTextDelta = false
        var sawReasoningDelta = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: "plan</think>\n\nhel"))
                XCTAssertTrue(sawTextDelta, "text must be written while generation is running")
                XCTAssertTrue(sawReasoningDelta)
                try emit(OpenAIGeneratedDelta(text: "lo"))
                return OpenAIGenerationResult(
                    text: "plan</think>\n\nhello", promptTokens: 3, completionTokens: 2,
                    finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "reasoning":{"effort":"high"}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("response.output_text.delta") { sawTextDelta = true }
                if text.contains("response.reasoning_summary_text.delta") {
                    sawReasoningDelta = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("response.reasoning_summary_text.delta"), stream)
        XCTAssertTrue(stream.contains("response.output_text.delta"), stream)
        XCTAssertTrue(stream.contains("response.completed"), stream)
        XCTAssertTrue(stream.contains("\"type\":\"reasoning\""), stream)
    }

    func testAnthropicStreamsThinkingAndTextBeforeGenerationReturns() throws {
        var written = Data()
        var sawTextDelta = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n<think>\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: "plan</think>\n\nhel"))
                XCTAssertTrue(sawTextDelta, "text must be written while generation is running")
                try emit(OpenAIGeneratedDelta(text: "lo"))
                return OpenAIGenerationResult(
                    text: "plan</think>\n\nhello", promptTokens: 3, completionTokens: 2,
                    finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { data in
                if String(decoding: data, as: UTF8.self).contains("text_delta") {
                    sawTextDelta = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("thinking_delta"), stream)
        XCTAssertTrue(stream.contains("text_delta"), stream)
        XCTAssertTrue(stream.contains("signature_delta"), stream)
        XCTAssertTrue(stream.contains("message_delta"), stream)
        XCTAssertTrue(stream.contains("\"input_tokens\":3"), stream)
    }

    func testResponsesStreamsLiveToolCallBeforeGenerationReturns() throws {
        let call =
            "<tool_call>\n<function=lookup>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        var sawToolItem = false
        var sawToolDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: call))
                sawToolDuringGeneration = sawToolItem
                return OpenAIGenerationResult(
                    text: call, promptTokens: 3, completionTokens: 12,
                    finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "tools":[{"type":"function","name":"lookup",
               "parameters":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("response.output_item.added") && text.contains("function_call") {
                    sawToolItem = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawToolDuringGeneration)
        XCTAssertTrue(sawToolItem)
        XCTAssertTrue(
            String(decoding: written, as: UTF8.self).contains(
                "response.function_call_arguments.done"))
    }

    func testAnthropicStreamsLiveToolCallBeforeGenerationReturns() throws {
        let call =
            "<tool_call>\n<function=lookup>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        var sawToolBlock = false
        var sawToolDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: call))
                sawToolDuringGeneration = sawToolBlock
                return OpenAIGenerationResult(
                    text: call, promptTokens: 3, completionTokens: 12,
                    finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"name":"lookup","description":"Look up a record.",
               "input_schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("content_block_start") && text.contains("tool_use") {
                    sawToolBlock = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawToolDuringGeneration)
        XCTAssertTrue(sawToolBlock)
        XCTAssertTrue(
            String(decoding: written, as: UTF8.self).contains("input_json_delta"))
    }

    func testResponsesStreamsLiveForcedToolChoiceWithConstraintsEnabled() throws {
        let prefill = "<tool_call>\n<function=lookup>\n"
        let rest =
            "<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        var sawToolItem = false
        var sawToolDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: rest))
                sawToolDuringGeneration = sawToolItem
                return OpenAIGenerationResult(
                    text: rest, promptTokens: 3, completionTokens: 8,
                    finishReason: .stop)
            })
        router.supportsTokenConstraints = true
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "tool_choice":{"type":"function","name":"lookup"},
             "tools":[{"type":"function","name":"lookup",
               "parameters":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("response.output_item.added") && text.contains("function_call") {
                    sawToolItem = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawToolDuringGeneration)
        XCTAssertTrue(sawToolItem)
        XCTAssertTrue(
            String(decoding: written, as: UTF8.self).contains(prefill) == false)
    }

    func testAnthropicStreamsLiveForcedToolChoiceWithConstraintsEnabled() throws {
        let rest =
            "<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        var sawToolBlock = false
        var sawToolDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: rest))
                sawToolDuringGeneration = sawToolBlock
                return OpenAIGenerationResult(
                    text: rest, promptTokens: 3, completionTokens: 8,
                    finishReason: .stop)
            })
        router.supportsTokenConstraints = true
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "tool_choice":{"type":"tool","name":"lookup"},
             "tools":[{"name":"lookup","description":"Look up a record.",
               "input_schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("content_block_start") && text.contains("tool_use") {
                    sawToolBlock = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawToolDuringGeneration)
        XCTAssertTrue(sawToolBlock)
    }

    func testAnthropicLiveToolCallClosesOpenTextBlockFirst() throws {
        let text =
            "Checking. <tool_call>\n<function=lookup>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: text))
                return OpenAIGenerationResult(
                    text: text, promptTokens: 3, completionTokens: 12,
                    finishReason: .stop)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"name":"lookup","description":"Look up a record.",
               "input_schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        let firstTool = try XCTUnwrap(stream.range(of: "\"type\":\"tool_use\""))
        let firstStop = try XCTUnwrap(stream.range(of: "\"type\":\"content_block_stop\""))
        XCTAssertLessThan(firstStop.lowerBound, firstTool.lowerBound, stream)
    }

    func testResponsesStreamsLiveStructuredOutputWithConstraintsEnabled() throws {
        var written = Data()
        var sawTextDelta = false
        var sawTextDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: "{\"x\":"))
                sawTextDuringGeneration = sawTextDelta
                try emit(OpenAIGeneratedDelta(text: "1}"))
                return OpenAIGenerationResult(
                    text: "{\"x\":1}", promptTokens: 3, completionTokens: 4,
                    finishReason: .stop)
            })
        router.supportsTokenConstraints = true
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "text":{"format":{"type":"json_schema","name":"Result",
               "schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { data in
                if String(decoding: data, as: UTF8.self).contains("response.output_text.delta") {
                    sawTextDelta = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawTextDuringGeneration)
        XCTAssertTrue(
            String(decoding: written, as: UTF8.self).contains("response.completed"))
    }

    func testResponsesStreamsStructuredOutputWithAutoToolCallLive() throws {
        let call =
            "<tool_call>\n<function=lookup>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        var sawToolItem = false
        var sawToolDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: call))
                sawToolDuringGeneration = sawToolItem
                return OpenAIGenerationResult(
                    text: call, promptTokens: 3, completionTokens: 12,
                    finishReason: .stop)
            })
        router.supportsTokenConstraints = true
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "text":{"format":{"type":"json_schema","name":"Result",
               "schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}},
             "tools":[{"type":"function","name":"lookup",
               "parameters":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("response.output_item.added") && text.contains("function_call") {
                    sawToolItem = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawToolDuringGeneration)
        XCTAssertTrue(sawToolItem)
        XCTAssertTrue(
            String(decoding: written, as: UTF8.self).contains(
                "response.function_call_arguments.done"))
    }

    func testAnthropicStreamsLiveStructuredOutputWithConstraintsEnabled() throws {
        var written = Data()
        var sawTextDelta = false
        var sawTextDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: "{\"ok\":"))
                sawTextDuringGeneration = sawTextDelta
                try emit(OpenAIGeneratedDelta(text: "true}"))
                return OpenAIGenerationResult(
                    text: "{\"ok\":true}", promptTokens: 3, completionTokens: 4,
                    finishReason: .stop)
            })
        router.supportsTokenConstraints = true
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "output_config":{"format":{"type":"json_schema",
               "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
                 "required":["ok"]}}}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { data in
                if String(decoding: data, as: UTF8.self).contains("text_delta") {
                    sawTextDelta = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawTextDuringGeneration)
        XCTAssertTrue(
            String(decoding: written, as: UTF8.self).contains("message_stop"))
    }

    func testAnthropicStreamsStructuredOutputWithAutoToolCallLive() throws {
        let call =
            "<tool_call>\n<function=lookup>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        var written = Data()
        var sawToolBlock = false
        var sawToolDuringGeneration = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateTextWithEvents: { _, _, _, emit in
                try emit(OpenAIGeneratedDelta(text: call))
                sawToolDuringGeneration = sawToolBlock
                return OpenAIGenerationResult(
                    text: call, promptTokens: 3, completionTokens: 12,
                    finishReason: .stop)
            })
        router.supportsTokenConstraints = true
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"hi"}],
             "output_config":{"format":{"type":"json_schema",
               "schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}},
             "tools":[{"name":"lookup","description":"Look up a record.",
               "input_schema":{"type":"object","properties":{"x":{"type":"integer"}},
                 "required":["x"]}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { data in
                let text = String(decoding: data, as: UTF8.self)
                if text.contains("content_block_start") && text.contains("tool_use") {
                    sawToolBlock = true
                }
                written.append(data)
            })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertTrue(sawToolDuringGeneration)
        XCTAssertTrue(sawToolBlock)
    }

    func testResponsesReasoningItemsArePreservedInHistory() throws {
        var seenMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                seenMessages = messages
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in ("ok", 3, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":[
              {"type":"reasoning",
               "summary":[{"type":"summary_text","text":"thought"}],
               "content":[{"type":"reasoning_text","text":"detail"}]},
              {"type":"message","role":"assistant","content":[
                {"type":"output_text","text":"visible"}]},
              {"type":"message","role":"user","content":[
                {"type":"input_text","text":"next"}]}
            ]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let assistant = try XCTUnwrap(seenMessages.first { $0.role == "assistant" })
        XCTAssertEqual(assistant.reasoningContent, "thought\n\ndetail")
        XCTAssertEqual(assistant.content, "visible")
        XCTAssertEqual(seenMessages.last?.role, "user")
    }

    func testResponsesNamespaceFlattensToolsAndRestoresOutputShape() throws {
        var seenTools: [SendableJSON]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                ("<tool_call>\n<function=crm.lookup>\n<parameter=q>\nswift\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"look it up",
             "tools":[{"type":"namespace","name":"crm","description":"CRM tools",
               "tools":[{"type":"function","name":"lookup","description":"search",
                 "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}]}
            """.utf8)
        let object = try jsonObject(
            router.handle(method: "POST", path: "/v1/responses", body: body))
        let names = seenTools?.compactMap {
            ToolChoicePlan.name(of: $0)
        } ?? []
        XCTAssertEqual(names, ["crm.lookup"])
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        let call = try XCTUnwrap(output.first { $0["type"] as? String == "function_call" })
        XCTAssertEqual(call["name"] as? String, "lookup")
        XCTAssertEqual(call["namespace"] as? String, "crm")
        XCTAssertEqual(call["arguments"] as? String, "{\"q\":\"swift\"}")
    }

    func testResponsesClientToolSearchReturnsCallAndLoadsOutputTools() throws {
        var seenTools: [SendableJSON]?
        var calls = 0
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, options in
                seenTools = options.tools
                return "<|im_start|>assistant\n"
            },
            generateText: { _, _ in
                calls += 1
                if calls == 1 {
                    return
                        ("<tool_call>\n<function=tool_search>\n<parameter=query>\nfind tools\n</parameter>\n</function>\n</tool_call>", 3, 9)
                }
                return
                    ("<tool_call>\n<function=loaded>\n<parameter=value>\nhi\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let searchSpec = """
            {"type":"tool_search","execution":"client","description":"Find tools",
             "parameters":{"type":"object","properties":{"query":{"type":"string"}},
               "required":["query"],"additionalProperties":false}}
            """
        let first = try jsonObject(
            router.handle(
                method: "POST", path: "/v1/responses",
                body: Data(
                    """
                    {"model":"qwen3.8-flash-next","input":"find a tool",
                     "tools":[\(searchSpec)]}
                    """.utf8)))
        let firstOutput = try XCTUnwrap(first["output"] as? [[String: Any]])
        let searchCall = try XCTUnwrap(firstOutput.first { $0["type"] as? String == "tool_search_call" })
        XCTAssertEqual(searchCall["execution"] as? String, "client")
        let arguments = try XCTUnwrap(searchCall["arguments"] as? [String: Any])
        XCTAssertEqual(arguments["query"] as? String, "find tools")
        XCTAssertEqual(
            Set(seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? []), ["tool_search"])

        let second = try jsonObject(
            router.handle(
                method: "POST", path: "/v1/responses",
                body: Data(
                    """
                    {"model":"qwen3.8-flash-next","input":[
                      {"type":"tool_search_output","execution":"client",
                       "call_id":"\(searchCall["call_id"] as? String ?? "")","status":"completed",
                       "tools":[{"type":"function","name":"loaded","description":"loaded tool",
                         "parameters":{"type":"object","properties":{"value":{"type":"string"}}}}]},
                      {"type":"message","role":"user","content":"use it"}
                    ],"tools":[\(searchSpec)]}
                    """.utf8)))
        let secondOutput = try XCTUnwrap(second["output"] as? [[String: Any]])
        let functionCall = try XCTUnwrap(secondOutput.first { $0["type"] as? String == "function_call" })
        XCTAssertEqual(functionCall["name"] as? String, "loaded")
        XCTAssertEqual(
            Set(seenTools?.compactMap { ToolChoicePlan.name(of: $0) } ?? []),
            ["tool_search", "loaded"])
    }

    func testResponsesCustomToolGrammarIsValidated() throws {
        let tool = """
            [{"type":"custom","name":"code_exec","description":"run code",
              "format":{"type":"grammar","syntax":"regex","definition":"[0-9]+"}}]
            """
        let invalidRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                ("<tool_call>\n<function=code_exec>\n<parameter=input>\nnot-numeric\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let invalid = invalidRouter.handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","input":"run it","tools":\(tool)}
                """.utf8))
        XCTAssertEqual(invalid.statusCode, 500)
        XCTAssertTrue(String(decoding: invalid.body, as: UTF8.self).contains("grammar"))

        let validRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                ("<tool_call>\n<function=code_exec>\n<parameter=input>\n123\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let valid = validRouter.handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","input":"run it","tools":\(tool)}
                """.utf8))
        let validObject = try jsonObject(valid)
        let validOutput = try XCTUnwrap(validObject["output"] as? [[String: Any]])
        let call = try XCTUnwrap(validOutput.first { $0["type"] as? String == "custom_tool_call" })
        XCTAssertEqual(call["input"] as? String, "123")
    }

    func testResponsesRequiredToolChoiceRequiresAnActualCall() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("text instead of a call", 3, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","tool_choice":"required",
             "tools":[{"type":"function","name":"f",
               "parameters":{"type":"object"}}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 500)
        XCTAssertTrue(
            String(decoding: response.body, as: UTF8.self).contains("required a tool call"))
    }

    func testChatRequiredToolChoiceRequiresAnActualCall() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _ in ("text instead of a call", 3, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
             "tool_choice":"required",
             "tools":[{"type":"function","function":{"name":"f",
               "parameters":{"type":"object"}}}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 500)
        XCTAssertTrue(
            String(decoding: response.body, as: UTF8.self).contains("required a tool call"))
    }

    func testChatCustomToolGrammarIsValidated() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "<|im_start|>assistant\n" },
            generateText: { _, _ in
                ("<tool_call>\n<function=code_exec>\n<parameter=input>\nnot-numeric\n</parameter>\n</function>\n</tool_call>", 3, 9)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"run"}],
             "tools":[{"type":"custom","custom":{"name":"code_exec",
               "format":{"type":"grammar","grammar":{
                 "syntax":"regex","definition":"[0-9]+"}}}}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 500)
        XCTAssertTrue(String(decoding: response.body, as: UTF8.self).contains("grammar"))
    }

    private func jsonObject(_ response: OpenAIHTTPResponse) throws -> [String: Any] {
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    func testResponsesEndpointMapsTextAndImage() throws {
        var capturedAttachments: [OpenAIMediaAttachment] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { _, attachments, _, _ in
                capturedAttachments = attachments
                return OpenAIGenerationResult(text: "ok", promptTokens: 1, completionTokens: 1, finishReason: .stop)
            }
        )
        let image = Data([0xFF, 0xD8, 0xFF, 0xD9]).base64EncodedString()
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_output_tokens":8,
             "input":[{"type":"message","role":"user","content":[
               {"type":"input_text","text":"what is this"},
               {"type":"input_image","image_url":"data:image/jpeg;base64,\(image)"}]}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(capturedAttachments.count, 1)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        XCTAssertEqual(object["object"] as? String, "response")
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        let content = try XCTUnwrap(output.first?["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["text"] as? String, "ok")
    }

    func testAnthropicMessagesEndpointMapsTextAndPDF() throws {
        var capturedAttachments: [OpenAIMediaAttachment] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { _, attachments, _, _ in
                capturedAttachments = attachments
                return OpenAIGenerationResult(text: "ok", promptTokens: 1, completionTokens: 1, finishReason: .stop)
            }
        )
        let pdf = Data([0x25, 0x50, 0x44, 0x46]).base64EncodedString()
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":[
               {"type":"text","text":"title?"},
               {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"\(pdf)"}}]}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(capturedAttachments.count, 1)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        XCTAssertEqual(object["type"] as? String, "message")
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["text"] as? String, "ok")
    }

    func testResponsesAndAnthropicStreamComplete() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        for (path, body) in [
            ("/v1/responses", Data(#"{"model":"qwen3.8-flash-next","input":"hi","stream":true}"#.utf8)),
            (
                "/v1/messages",
                Data(#"{"model":"qwen3.8-flash-next","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#.utf8)
            )
        ] {
            var written = Data()
            let response = router.handle(
                method: "POST", path: path, body: body,
                streamEventWriter: { written.append($0) })
            XCTAssertEqual(response.statusCode, 200)
            let text = String(decoding: written, as: UTF8.self)
            XCTAssertTrue(text.contains(path == "/v1/responses" ? "response.completed" : "message_stop"), text)
        }
    }

    func testResponsesVideoInputAndCountTokens() throws {
        var captured: [OpenAIMediaAttachment] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { _, attachments, _, _ in
                captured = attachments
                return OpenAIGenerationResult(text: "ok", promptTokens: 1, completionTokens: 1, finishReason: .stop)
            }
        )
        let video = Data([0x00, 0x00, 0x00, 0x18]).base64EncodedString()
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_output_tokens":8,
             "input":[{"type":"message","role":"user","content":[
               {"type":"input_text","text":"what is this"},
               {"type":"input_video","video_url":"data:video/mp4;base64,\(video)"}]}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        XCTAssertEqual(captured.count, 1)
        if case .video = captured[0] {} else { XCTFail("expected a video attachment") }

        let count = router.handle(
            method: "POST", path: "/v1/messages/count_tokens",
            body: Data(#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hello world"}]}"#.utf8))
        XCTAssertEqual(count.statusCode, 200)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: count.body) as? [String: Any])
        XCTAssertGreaterThan(object["input_tokens"] as? Int ?? 0, 0)
    }

    func testAnthropicStopSequenceAndToolResult() throws {
        var capturedPrompt = ""
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { prompt, _, _, _ in
                capturedPrompt = prompt
                return OpenAIGenerationResult(text: "helloSTOPworld", promptTokens: 1, completionTokens: 1, finishReason: .stop)
            }
        )
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,"stop_sequences":["STOP"],
             "messages":[
               {"role":"user","content":[
                 {"type":"tool_result","content":[{"type":"text","text":"tool says hi"}]},
                 {"type":"text","text":"continue"}]}]}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["text"] as? String, "hello")
        XCTAssertEqual(object["stop_reason"] as? String, "stop_sequence")
        XCTAssertTrue(capturedPrompt.contains("tool says hi"), capturedPrompt)
    }

    func testLargeBodyIsNotMistakenForHeaders() throws {
        let body =
            "{\"model\":\"qwen3.8-flash-next-hybrid\",\"prompt\":\""
            + String(repeating: "x", count: 200_000) + "\"}"
        let header =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            + "Content-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\n\r\n"
        let response = try serveRaw(Data(header.utf8) + Data(body.utf8))
        let text = String(decoding: response, as: UTF8.self)
        XCTAssertTrue(text.contains("HTTP/1.1 200"), String(text.prefix(200)))
    }

    func testHTTPServerEmitsSSEKeepaliveHeartbeatsDuringLongPrefill() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                // Simulate a quiet multi-chunk cold prefill longer than 2 keepalive intervals.
                Thread.sleep(forTimeInterval: 0.45)
                try emit("ready")
                return OpenAIGenerationResult(
                    text: "ready", promptTokens: 64, completionTokens: 1, finishReason: .stop)
            }
        )
        let server = try OpenAIHTTPServer(
            host: "127.0.0.1", port: 0, router: router,
            readTimeoutSeconds: 5.0, sseKeepaliveIntervalSeconds: 0.15)
        defer { server.stop() }

        for (path, body) in [
            (
                "/v1/chat/completions",
                #"{"model":"qwen3.8-flash-next","stream":true,"messages":[{"role":"user","content":"hi"}]}"#
            ),
            (
                "/v1/completions",
                #"{"model":"qwen3.8-flash-next","stream":true,"prompt":"hi","max_tokens":4}"#
            ),
            (
                "/v1/messages",
                #"{"model":"qwen3.8-flash-next","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#
            ),
            (
                "/v1/responses",
                #"{"model":"qwen3.8-flash-next","stream":true,"input":"hi"}"#
            ),
        ] {
            let exp = expectation(description: "keepalive-\(path)")
            Thread.detachNewThread {
                try? server.acceptOne()
                exp.fulfill()
            }
            let client = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            XCTAssertGreaterThanOrEqual(client, 0)
            defer { Darwin.close(client) }
            var address = sockaddr_in()
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            address.sin_family = sa_family_t(AF_INET)
            address.sin_port = server.port.bigEndian
            XCTAssertEqual(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr), 1)
            let connected = withUnsafePointer(to: &address) { pointer in
                pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.connect(client, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            XCTAssertEqual(connected, 0)

            let bodyBytes = Data(body.utf8)
            let header =
                "POST \(path) HTTP/1.1\r\nHost: localhost\r\n"
                + "Content-Type: application/json\r\nContent-Length: \(bodyBytes.count)\r\n\r\n"
            let rawRequest = [UInt8](Data(header.utf8) + bodyBytes)
            var sent = 0
            while sent < rawRequest.count {
                let n = try rawRequest.withUnsafeBytes { ptr in
                    try Darwin.write(client, XCTUnwrap(ptr.baseAddress) + sent, rawRequest.count - sent)
                }
                XCTAssertGreaterThan(n, 0)
                sent += n
            }
            Darwin.shutdown(client, SHUT_WR)

            var response = Data()
            var firstChunkElapsedSec: Double?
            let start = Date()
            var buf = [UInt8](repeating: 0, count: 4096)
            while true {
                let n = Darwin.read(client, &buf, buf.count)
                if n <= 0 { break }
                if firstChunkElapsedSec == nil {
                    firstChunkElapsedSec = Date().timeIntervalSince(start)
                }
                response.append(buf, count: n)
            }
            wait(for: [exp], timeout: 5.0)

            let text = String(decoding: response, as: UTF8.self)
            XCTAssertTrue(text.contains("HTTP/1.1 200 OK"), "path=\(path) resp=\(text)")
            XCTAssertTrue(text.contains(": ttdd-keepalive\n\n"), "path=\(path) missing keepalive: \(text)")
            XCTAssertLessThan(
                try XCTUnwrap(firstChunkElapsedSec), 0.25,
                "path=\(path) headers must flush immediately before prefill completes")
            XCTAssertTrue(text.contains("ready"), "path=\(path) missing generated token: \(text)")
        }
    }

    private func serveRaw(_ request: String) throws -> Data {
        try serveRaw(Data(request.utf8))
    }

    private func serveRaw(_ request: Data) throws -> Data {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
        defer { server.stop() }
        let exp = expectation(description: "raw request")
        Thread.detachNewThread {
            try? server.acceptOne()
            exp.fulfill()
        }
        let client = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(client, 0)
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = server.port.bigEndian
        XCTAssertEqual(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr), 1)
        let connected = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(client, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(connected, 0)
        defer { Darwin.close(client) }
        let bytes = [UInt8](request)
        var offset = 0
        while offset < bytes.count {
            let written = try bytes.withUnsafeBytes { pointer in
                try Darwin.write(client, XCTUnwrap(pointer.baseAddress) + offset, bytes.count - offset)
            }
            XCTAssertGreaterThan(written, 0)
            offset += written
        }
        Darwin.shutdown(client, SHUT_WR)
        var response = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = Darwin.read(client, &buffer, buffer.count)
            if count <= 0 { break }
            response.append(buffer, count: count)
        }
        wait(for: [exp], timeout: 5.0)
        return response
    }

    func testBearerAndXAPIKeyAuthenticationProtectRoutesWhileKeepingHealthOpen() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        router.apiKey = "ttdd-secret-key"

        // `/health` and `/ready` remain unauthenticated for local probes.
        XCTAssertEqual(
            router.handle(method: "GET", path: "/health", body: Data()).statusCode, 200)
        XCTAssertEqual(
            router.handle(method: "GET", path: "/ready", body: Data()).statusCode, 200)

        // Unauthenticated or wrong-key calls to `/v1/*` fail closed with 401.
        XCTAssertEqual(
            router.handle(method: "GET", path: "/v1/models", body: Data()).statusCode, 401)
        XCTAssertEqual(
            router.handle(
                method: "GET", path: "/v1/models", body: Data(),
                headers: ["authorization": "Bearer wrong-key"]
            ).statusCode, 401)
        let anthropicUnauth = router.handle(
            method: "POST", path: "/v1/messages",
            body: Data(#"{"model":"qwen3.8-flash-next","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#.utf8),
            headers: ["anthropic-version": "2026-10-21", "x-api-key": "wrong"])
        XCTAssertEqual(anthropicUnauth.statusCode, 401)

        // Valid Bearer or x-api-key succeeds.
        XCTAssertEqual(
            router.handle(
                method: "GET", path: "/v1/models", body: Data(),
                headers: ["Authorization": "Bearer ttdd-secret-key"]
            ).statusCode, 200)
        XCTAssertEqual(
            router.handle(
                method: "GET", path: "/v1/models", body: Data(),
                headers: ["x-api-key": "ttdd-secret-key"]
            ).statusCode, 200)
    }

    func testOmittedMaxTokensDefaultsTo32768WhileExplicitHigherLimitStillWorks() throws {
        var seenMaxTokens: [Int] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, maxTokens in
                seenMaxTokens.append(maxTokens)
                return ("ok", 2, 1)
            }
        )
        let omittedChat = Data(
            #"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: omittedChat).statusCode,
            200)
        XCTAssertEqual(seenMaxTokens.last, OpenAIClusterRouter.defaultGenerationTokens)
        XCTAssertEqual(OpenAIClusterRouter.defaultGenerationTokens, 32_768)

        let explicitLarge = Data(
            #"{"model":"qwen3.8-flash-next","max_tokens":65536,"messages":[{"role":"user","content":"hi"}]}"#.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: explicitLarge).statusCode,
            200)
        XCTAssertEqual(seenMaxTokens.last, 65_536)
    }

    func testDeeplyNestedJSONAndUnsafeRegexAndOversizedToolCatalogFailClosed() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let depth = OpenAIClusterRouter.maxJSONNestingDepth + 16
        let nestedJSON = Data(
            (String(repeating: "[", count: depth) + "1" + String(repeating: "]", count: depth)).utf8)
        let nestedResp = router.handle(
            method: "POST", path: "/v1/chat/completions", body: nestedJSON)
        XCTAssertEqual(nestedResp.statusCode, 400)

        // Catastrophic backtracking nested-quantifier regex grammar is rejected at catalog build.
        XCTAssertFalse(BoundedClientRegex.isSafePattern("(a+)+$"))
        XCTAssertFalse(BoundedClientRegex.isSafePattern("([a-zA-Z0-9]*)*"))
        XCTAssertFalse(BoundedClientRegex.isSafePattern("(a|aa)+"))
        XCTAssertTrue(BoundedClientRegex.isSafePattern("[a-z0-9_-]{1,64}"))

        let evilRegexBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"type":"custom","custom":{"name":"bad","format":{"type":"grammar","syntax":"regex","definition":"(a+)+"}}}]}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: evilRegexBody).statusCode,
            400)

        // Oversized tool catalog (> 256 tools) is rejected cleanly with 400.
        let tooManyTools: [[String: Any]] = (0..<(OpenAIToolCatalogBuilder.maxToolDefinitions + 1)).map { i in
            [
                "type": "function",
                "function": ["name": "fn_\(i)", "parameters": ["type": "object"]],
            ]
        }
        let oversizedToolsBody = try JSONSerialization.data(withJSONObject: [
            "model": "qwen3.8-flash-next",
            "max_tokens": 8,
            "messages": [["role": "user", "content": "hi"]],
            "tools": tooManyTools,
        ])
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: oversizedToolsBody).statusCode,
            400)
    }

    func testCountTokensEnforcesReadinessAndModelIdentity() {
        let notReadyRouter = OpenAIClusterRouter(
            readinessCheck: { false },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let validMsg = Data(
            #"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        let validResp = Data(
            #"{"model":"qwen3.8-flash-next","input":"hi"}"#.utf8)
        XCTAssertEqual(
            notReadyRouter.handle(method: "POST", path: "/v1/messages/count_tokens", body: validMsg).statusCode,
            503)
        XCTAssertEqual(
            notReadyRouter.handle(method: "POST", path: "/v1/responses/input_tokens", body: validResp).statusCode,
            503)

        let readyRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) }
        )
        let wrongModelMsg = Data(
            #"{"model":"wrong-model","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        XCTAssertEqual(
            readyRouter.handle(method: "POST", path: "/v1/messages/count_tokens", body: wrongModelMsg).statusCode,
            404)
    }
}
