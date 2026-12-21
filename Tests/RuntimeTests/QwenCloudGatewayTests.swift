import Foundation
import XCTest
@testable import CLI

private final class RequestCapture: @unchecked Sendable {
    private let lock = NSLock()
    private var requests: [URLRequest] = []

    func append(_ request: URLRequest) {
        lock.lock()
        requests.append(request)
        lock.unlock()
    }

    var all: [URLRequest] {
        lock.lock()
        defer { lock.unlock() }
        return requests
    }
}

private final class DataBox: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()

    func append(_ value: Data) {
        lock.lock()
        data.append(value)
        lock.unlock()
    }

    var value: Data {
        lock.lock()
        defer { lock.unlock() }
        return data
    }
}

private class QwenCloudMockURLProtocol: URLProtocol {
    nonisolated(unsafe) static var handler:
        ((URLRequest) throws -> (HTTPURLResponse, [Data]))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
            client?.urlProtocol(
                self, didFailWithError: QwenCloudGatewayError.transport("missing mock handler"))
            return
        }
        let (response, chunks): (HTTPURLResponse, [Data])
        do {
            (response, chunks) = try handler(request)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
            return
        }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        for chunk in chunks {
            client?.urlProtocol(self, didLoad: chunk)
        }
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

final class QwenCloudGatewayTests: XCTestCase {
    private let cloudModel = "qwen4-35b-a3b"

    private func configuration(
        model: String? = nil, base: String = "https://example.invalid/compatible-mode/v1"
    ) -> QwenCloudGatewayConfiguration {
        QwenCloudGatewayConfiguration(
            apiKey: "test-key",
            openAIBaseURL: URL(string: base) ?? URL(fileURLWithPath: "/"),
            anthropicBaseURL: URL(string: "https://example.invalid/apps/anthropic")
                ?? URL(fileURLWithPath: "/"),
            model: model ?? cloudModel)
    }

    func testRouterForwardsImageGenerationWithConfiguredImageModel() throws {
        let capture = RequestCapture()
        let baseURL =
            URL(string: "https://example.invalid/compatible-mode/v1")
            ?? URL(fileURLWithPath: "/")
        let anthropicURL =
            URL(string: "https://example.invalid/apps/anthropic")
            ?? URL(fileURLWithPath: "/")
        let config = QwenCloudGatewayConfiguration(
            apiKey: "test-key",
            openAIBaseURL: baseURL,
            anthropicBaseURL: anthropicURL,
            model: cloudModel,
            imageModel: "qwen-image-test")
        let gateway = QwenCloudGateway(configuration: config) { request, streaming, _ in
            capture.append(request)
            XCTAssertFalse(streaming)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: Data("{\"data\":[{\"url\":\"https://example/image.png\"}]}".utf8),
                streamed: false)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true }, generateText: { _, _ in ("unused", 1, 1) })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"dall-e-3","prompt":"a red square","size":"1024x1024"}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/images/generations", body: body)
        XCTAssertEqual(response.statusCode, 200)
        let request = try XCTUnwrap(capture.all.first)
        XCTAssertEqual(request.url?.path, "/compatible-mode/v1/images/generations")
        XCTAssertEqual(
            request.value(forHTTPHeaderField: "Authorization"), "Bearer test-key")
        let sent = try XCTUnwrap(
            request.httpBody.flatMap {
                try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
            })
        XCTAssertEqual(sent["model"] as? String, "qwen-image-test")
        XCTAssertEqual(sent["prompt"] as? String, "a red square")
    }

    func testRouterForwardsEmbeddingsWithConfiguredEmbeddingModel() throws {
        let capture = RequestCapture()
        let baseURL =
            URL(string: "https://example.invalid/compatible-mode/v1")
            ?? URL(fileURLWithPath: "/")
        let anthropicURL =
            URL(string: "https://example.invalid/apps/anthropic")
            ?? URL(fileURLWithPath: "/")
        let config = QwenCloudGatewayConfiguration(
            apiKey: "test-key",
            openAIBaseURL: baseURL,
            anthropicBaseURL: anthropicURL,
            model: cloudModel,
            embeddingModel: "embedding-test")
        let gateway = QwenCloudGateway(configuration: config) { request, streaming, _ in
            capture.append(request)
            XCTAssertFalse(streaming)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: Data("{\"data\":[]}".utf8), streamed: false)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true }, generateText: { _, _ in ("unused", 1, 1) })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"text-embedding-3-small","input":"hello"}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/embeddings", body: body)
        XCTAssertEqual(response.statusCode, 200)
        let request = try XCTUnwrap(capture.all.first)
        XCTAssertEqual(request.url?.path, "/compatible-mode/v1/embeddings")
        let sent = try XCTUnwrap(
            request.httpBody.flatMap {
                try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
            })
        XCTAssertEqual(sent["model"] as? String, "embedding-test")
        XCTAssertEqual(sent["input"] as? String, "hello")
    }

    func testImageAndEmbeddingWithoutCloudKeyFailClosed() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true }, generateText: { _, _ in ("unused", 1, 1) })
        XCTAssertEqual(
            router.handle(
                method: "POST", path: "/v1/images/generations",
                body: Data(#"{"model":"x","prompt":"y"}"#.utf8)
            ).statusCode, 503)
        XCTAssertEqual(
            router.handle(
                method: "POST", path: "/v1/embeddings",
                body: Data(#"{"model":"x","input":"y"}"#.utf8)
            ).statusCode, 503)
    }

    private func decode(_ data: Data) throws -> [String: Any] {
        let object = try JSONSerialization.jsonObject(with: data)
        return try XCTUnwrap(object as? [String: Any])
    }

    private func systemContains(_ object: [String: Any], _ marker: String) -> Bool {
        if let system = object["system"] as? String { return system.contains(marker) }
        guard let blocks = object["system"] as? [[String: Any]] else { return false }
        return blocks.contains { ($0["text"] as? String)?.contains(marker) == true }
    }

    func testResponsesPlanMapsHostedAliasesAndRemovesPDFMarker() throws {
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "tools":[
               {"type":"function","name":"f","parameters":{"type":"object"}},
               {"type":"web_search"},
               {"type":"web_search_preview"},
               {"type":"t2i_search"},
               {"type":"i2i_search"},
               {"type":"pdf_parsing"},
               {"type":"code_interpreter"}
             ]}
            """.utf8)
        let plan = try XCTUnwrap(
            QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/responses", body: body,
                cloudModel: cloudModel))
        XCTAssertEqual(plan.kind, .responses)
        XCTAssertTrue(plan.stream)
        let object = try decode(plan.body)
        XCTAssertEqual(object["model"] as? String, cloudModel)
        let tools = try XCTUnwrap(object["tools"] as? [[String: Any]])
        XCTAssertEqual(
            tools.compactMap { $0["type"] as? String },
            ["function", "web_search", "web_search", "web_search_image", "image_search", "code_interpreter"])
    }

    func testAnthropicPlanMapsServerTools() throws {
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[
               {"name":"f","description":"","input_schema":{"type":"object"}},
               {"type":"web_search","name":"web_search"},
               {"type":"web_fetch","name":"web_fetch"},
               {"type":"pdf_parsing"}
             ]}
            """.utf8)
        let plan = try XCTUnwrap(
            QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/messages", body: body,
                cloudModel: cloudModel))
        XCTAssertEqual(plan.kind, .anthropicMessages)
        let object = try decode(plan.body)
        XCTAssertEqual(object["model"] as? String, cloudModel)
        let tools = try XCTUnwrap(object["tools"] as? [[String: Any]])
        XCTAssertEqual(tools.count, 3)
        XCTAssertNil(tools[0]["type"])
        XCTAssertEqual(tools[1]["type"] as? String, "web_search_20250305")
        XCTAssertEqual(tools[2]["type"] as? String, "web_fetch_20250910")
        XCTAssertTrue(
            systemContains(object, "x-anthropic-billing-header: cc_entrypoint=cli;"))
    }

    func testAnthropicPlanAddsWebSearchCompanionAndBillingHeader() throws {
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"type":"web_extractor","name":"web_extractor"}]}
            """.utf8)
        let plan = try XCTUnwrap(
            QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/messages", body: body,
                cloudModel: cloudModel))
        let object = try decode(plan.body)
        let tools = try XCTUnwrap(object["tools"] as? [[String: Any]])
        XCTAssertEqual(tools.count, 2)
        XCTAssertEqual(tools[0]["type"] as? String, "web_fetch_20250910")
        XCTAssertEqual(tools[1]["type"] as? String, "web_search_20250305")
        XCTAssertTrue(
            systemContains(object, "x-anthropic-billing-header: cc_entrypoint=cli;"))
    }

    func testChatPlanTurnsBuiltinsIntoFlags() throws {
        let body = Data(
            """
            {"model":"qwen3.8-flash-next",
             "messages":[{"role":"user","content":"hi"}],
             "tools":[
               {"type":"code_interpreter"},
               {"type":"function","function":{"name":"f","parameters":{"type":"object"}}}
             ]}
            """.utf8)
        let plan = try XCTUnwrap(
            QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/chat/completions", body: body,
                cloudModel: cloudModel))
        let object = try decode(plan.body)
        XCTAssertEqual(object["enable_code_interpreter"] as? Bool, true)
        let tools = try XCTUnwrap(object["tools"] as? [[String: Any]])
        XCTAssertEqual(tools.count, 1)
        XCTAssertEqual(tools[0]["type"] as? String, "function")

        let flagOnly = Data(
            """
            {"model":"qwen3.8-flash-next",
             "messages":[{"role":"user","content":"hi"}],"enable_search":true}
            """.utf8)
        XCTAssertNotNil(
            try QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/chat/completions", body: flagOnly,
                cloudModel: cloudModel))

        let unsupported = Data(
            """
            {"model":"qwen3.8-flash-next",
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"type":"web_extractor"}]}
            """.utf8)
        XCTAssertThrowsError(
            try QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/chat/completions", body: unsupported,
                cloudModel: cloudModel)
        ) { error in
            guard case QwenCloudGatewayError.unsupportedHostedTool = error else {
                return XCTFail("unexpected error: \(error)")
            }
        }
    }

    func testCloudModelAloneSelectsCloudButLocalModelDoesNot() throws {
        let cloud = Data(
            """
            {"model":"qwen4-35b-a3b","input":"hi"}
            """.utf8)
        let cloudPlan = try XCTUnwrap(
            QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/responses", body: cloud,
                cloudModel: cloudModel))
        XCTAssertEqual(cloudPlan.kind, .responses)
        let local = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi"}
            """.utf8)
        XCTAssertNil(
            try QwenCloudRoutePlanner.plan(
                method: "POST", path: "/v1/responses", body: local,
                cloudModel: cloudModel))
    }

    func testConfigurationReadsEnvironmentAndRejectsBadURL() throws {
        let base = try XCTUnwrap(
            QwenCloudGatewayConfiguration.fromEnvironment(
                ["DASHSCOPE_API_KEY": " env-key ", "TTDD_QWENCLOUD_MODEL": "qwen4-max"]))
        XCTAssertEqual(base.apiKey, "env-key")
        XCTAssertEqual(base.model, "qwen4-max")
        XCTAssertEqual(base.openAIBaseURL.absoluteString, QwenCloudGatewayConfiguration.defaultOpenAIBaseURL)
        XCTAssertNil(
            try QwenCloudGatewayConfiguration.fromEnvironment(
                ["DASHSCOPE_API_KEY": "   "]))
        XCTAssertThrowsError(
            try QwenCloudGatewayConfiguration.fromEnvironment(
                ["DASHSCOPE_API_KEY": "k", "TTDD_QWENCLOUD_BASE_URL": "not a url"]))
    }

    func testRouterForwardsHostedResponsesRequestAndUsesCloudAuth() throws {
        let capture = RequestCapture()
        let gateway = QwenCloudGateway(configuration: configuration()) { request, streaming, _ in
            capture.append(request)
            XCTAssertFalse(streaming)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: Data("{\"status\":\"completed\"}".utf8), streamed: false)
        }
        var localCalled = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "p" },
            generateText: { _, _ in
                localCalled = true
                return ("local", 1, 1)
            })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi",
             "tools":[{"type":"code_interpreter"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertFalse(localCalled)
        XCTAssertEqual(
            String(decoding: response.body, as: UTF8.self), "{\"status\":\"completed\"}")
        let request = try XCTUnwrap(capture.all.first)
        XCTAssertEqual(
            request.url?.absoluteString,
            "https://example.invalid/compatible-mode/v1/responses")
        XCTAssertEqual(
            request.value(forHTTPHeaderField: "Authorization"), "Bearer test-key")
        let forwarded = try decode(try XCTUnwrap(request.httpBody))
        XCTAssertEqual(forwarded["model"] as? String, cloudModel)
    }

    func testRouterStreamsCloudResponseThroughWriter() throws {
        let gateway = QwenCloudGateway(configuration: configuration()) { request, streaming, writer in
            XCTAssertTrue(streaming)
            XCTAssertEqual(
                request.value(forHTTPHeaderField: "Accept"), "text/event-stream")
            let chunk = Data("data: {\"type\":\"response.output_text.delta\"}\n\n".utf8)
            try writer?(chunk)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                body: chunk, streamed: true)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "p" },
            generateText: { _, _ in ("local", 1, 1) })
        router.qwenCloudGateway = gateway
        var streamed = Data()
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi","stream":true,
             "tools":[{"type":"code_interpreter"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body,
            streamEventWriter: { streamed.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(
            String(decoding: streamed, as: UTF8.self),
            "data: {\"type\":\"response.output_text.delta\"}\n\n")
    }

    func testRouterForwardsAnthropicHostedRequestToCloudEndpoint() throws {
        let capture = RequestCapture()
        let gateway = QwenCloudGateway(configuration: configuration()) { request, streaming, _ in
            capture.append(request)
            XCTAssertFalse(streaming)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: Data("{\"type\":\"message\"}".utf8), streamed: false)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("local", 1, 1) })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"hi"}],
             "tools":[{"type":"web_search","name":"web_search"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body)
        XCTAssertEqual(response.statusCode, 200)
        let request = try XCTUnwrap(capture.all.first)
        XCTAssertEqual(
            request.url?.absoluteString,
            "https://example.invalid/apps/anthropic/v1/messages")
        XCTAssertEqual(request.value(forHTTPHeaderField: "x-api-key"), "test-key")
        XCTAssertEqual(
            request.value(forHTTPHeaderField: "anthropic-version"), "2023-06-01")
    }

    func testRouterForwardsCloudModelRequestWithoutHostedTools() throws {
        let capture = RequestCapture()
        let gateway = QwenCloudGateway(configuration: configuration()) { request, _, _ in
            capture.append(request)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: Data("{\"status\":\"completed\"}".utf8), streamed: false)
        }
        var localCalled = false
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "p" },
            generateText: { _, _ in
                localCalled = true
                return ("local", 1, 1)
            })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"qwen4-35b-a3b","input":"hi"}
            """.utf8)
        let response = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertFalse(localCalled)
        XCTAssertEqual(capture.all.count, 1)
    }

    func testRouterRecordsCloudChatUsageInBillingLedger() throws {
        let gateway = QwenCloudGateway(configuration: configuration()) { _, _, _ in
            let body = Data(
                """
                {"id":"chatcmpl-cloud","model":"qwen4-35b-a3b","choices":[],
                 "usage":{"prompt_tokens":100,"completion_tokens":20,
                   "prompt_tokens_details":{"cached_tokens":60,"cache_write_tokens":30}}}
                """.utf8)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: body, streamed: false)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 1, 1) })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        let summary = try decode(
            router.handle(method: "GET", path: "/v1/usage", body: Data()).body)
        XCTAssertEqual(summary["request_count"] as? Int, 1)
        XCTAssertEqual(summary["input_tokens"] as? Int, 10)
        XCTAssertEqual(summary["output_tokens"] as? Int, 20)
        XCTAssertEqual(summary["cache_read_tokens"] as? Int, 60)
        XCTAssertEqual(summary["cache_write_tokens"] as? Int, 30)
        let records = try XCTUnwrap(summary["requests"] as? [[String: Any]])
        XCTAssertEqual(records.first?["id"] as? String, "chatcmpl-cloud")
        XCTAssertEqual(records.first?["model"] as? String, "qwen4-35b-a3b")
        XCTAssertEqual(records.first?["endpoint"] as? String, "/v1/chat/completions")
    }

    func testRouterRecordsCloudAnthropicStreamUsage() throws {
        let sse = Data(
            """
            event: message_start
            data: {"type":"message_start","message":{"id":"msg_cloud","model":"qwen4-35b-a3b","usage":{"input_tokens":10,"output_tokens":0,"cache_read_input_tokens":4,"cache_creation_input_tokens":2}}}

            event: message_delta
            data: {"type":"message_delta","usage":{"output_tokens":5}}

            event: message_stop
            data: {"type":"message_stop"}

            """.utf8)
        let gateway = QwenCloudGateway(configuration: configuration()) { _, streaming, writer in
            XCTAssertTrue(streaming)
            try writer?(sse)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                body: sse, streamed: true)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 1, 1) })
        router.qwenCloudGateway = gateway
        let body = Data(
            """
            {"model":"qwen4-35b-a3b","stream":true,"max_tokens":16,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        var streamed = Data()
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            streamEventWriter: { streamed.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let summary = try decode(
            router.handle(method: "GET", path: "/v1/usage", body: Data()).body)
        XCTAssertEqual(summary["request_count"] as? Int, 1)
        XCTAssertEqual(summary["input_tokens"] as? Int, 10)
        XCTAssertEqual(summary["output_tokens"] as? Int, 5)
        XCTAssertEqual(summary["cache_read_tokens"] as? Int, 4)
        XCTAssertEqual(summary["cache_write_tokens"] as? Int, 2)
        let records = try XCTUnwrap(summary["requests"] as? [[String: Any]])
        XCTAssertEqual(records.first?["id"] as? String, "msg_cloud")
        XCTAssertEqual(records.first?["endpoint"] as? String, "/v1/messages")
    }

    func testRouterRecordsEmbeddingUsageInBillingLedger() throws {
        let config = QwenCloudGatewayConfiguration(
            apiKey: "test-key",
            openAIBaseURL: URL(string: "https://example.invalid/compatible-mode/v1")
                ?? URL(fileURLWithPath: "/"),
            anthropicBaseURL: URL(string: "https://example.invalid/apps/anthropic")
                ?? URL(fileURLWithPath: "/"),
            model: cloudModel, embeddingModel: "embedding-test")
        let gateway = QwenCloudGateway(configuration: config) { _, _, _ in
            let body = Data(
                """
                {"data":[],"usage":{"prompt_tokens":7,"total_tokens":7}}
                """.utf8)
            return QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: body, streamed: false)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 1, 1) })
        router.qwenCloudGateway = gateway
        let response = router.handle(
            method: "POST", path: "/v1/embeddings",
            body: Data(#"{"model":"x","input":"hello"}"#.utf8))
        XCTAssertEqual(response.statusCode, 200)
        let summary = try decode(
            router.handle(method: "GET", path: "/v1/usage", body: Data()).body)
        XCTAssertEqual(summary["request_count"] as? Int, 1)
        XCTAssertEqual(summary["input_tokens"] as? Int, 7)
        XCTAssertEqual(summary["output_tokens"] as? Int, 0)
        let records = try XCTUnwrap(summary["requests"] as? [[String: Any]])
        XCTAssertEqual(records.first?["endpoint"] as? String, "/v1/embeddings")
        XCTAssertEqual(records.first?["model"] as? String, "embedding-test")
    }

    func testRouterRejectsHostedRequestWhenCloudIsNotConfigured() throws {
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hi",
             "tools":[{"type":"web_search"}]}
            """.utf8)
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("local", 1, 1) })
        let response = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 503)
        XCTAssertTrue(
            String(decoding: response.body, as: UTF8.self).contains(
                "Qwen Cloud hosted tools are not configured"))
    }

    func testModelsListAdvertisesConfiguredCloudModel() throws {
        let gateway = QwenCloudGateway(configuration: configuration()) { _, _, _ in
            QwenCloudUpstreamResponse(
                statusCode: 200, statusText: "OK", contentType: "application/json",
                body: Data(), streamed: false)
        }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("local", 1, 1) })
        router.qwenCloudGateway = gateway
        let response = router.handle(method: "GET", path: "/v1/models", body: Data())
        XCTAssertEqual(response.statusCode, 200)
        let object = try decode(response.body)
        let models = try XCTUnwrap(object["data"] as? [[String: Any]])
        XCTAssertEqual(Set(models.compactMap { $0["id"] as? String }), ["qwen3.8-flash-next", cloudModel])
        let specific = router.handle(
            method: "GET", path: "/v1/models/\(cloudModel)", body: Data())
        XCTAssertEqual(specific.statusCode, 200)
    }

    func testLiveURLSessionTransportStreamsEventStream() throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [QwenCloudMockURLProtocol.self]
        let chunks = [
            Data("event: response.output_text.delta\ndata: {\"delta\":\"a\"}\n\n".utf8),
            Data("data: [DONE]\n\n".utf8),
        ]
        QwenCloudMockURLProtocol.handler = { request in
            let response = try XCTUnwrap(HTTPURLResponse(
                url: try XCTUnwrap(request.url),
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "text/event-stream"]))
            return (response, chunks)
        }
        defer { QwenCloudMockURLProtocol.handler = nil }
        let box = DataBox()
        let request = URLRequest(url: URL(string: "https://example.invalid/responses") ?? URL(fileURLWithPath: "/"))
        let result = try QwenCloudURLSessionTransport.send(
            request, streaming: true, writer: { box.append($0) },
            maxBytes: 1024 * 1024, timeoutSeconds: 5,
            protocolConfiguration: configuration)
        XCTAssertTrue(result.streamed)
        XCTAssertEqual(result.statusCode, 200)
        XCTAssertEqual(result.body, chunks.reduce(Data(), +))
        XCTAssertEqual(box.value, chunks.reduce(Data(), +))
    }

    func testLiveURLSessionTransportReturnsUpstreamErrorBody() throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [QwenCloudMockURLProtocol.self]
        let body = Data("{\"error\":{\"message\":\"bad key\"}}".utf8)
        QwenCloudMockURLProtocol.handler = { request in
            let response = try XCTUnwrap(HTTPURLResponse(
                url: try XCTUnwrap(request.url),
                statusCode: 401,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"]))
            return (response, [body])
        }
        defer { QwenCloudMockURLProtocol.handler = nil }
        let request = URLRequest(url: URL(string: "https://example.invalid/responses") ?? URL(fileURLWithPath: "/"))
        let result = try QwenCloudURLSessionTransport.send(
            request, streaming: true, writer: { _ in }, maxBytes: 1024 * 1024,
            timeoutSeconds: 5, protocolConfiguration: configuration)
        XCTAssertFalse(result.streamed)
        XCTAssertEqual(result.statusCode, 401)
        XCTAssertEqual(result.body, body)
        XCTAssertEqual(result.contentType, "application/json")
    }
}
