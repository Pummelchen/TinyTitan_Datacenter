import Foundation
import XCTest
@testable import CLI

final class OpenAIServerTests: XCTestCase {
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
        XCTAssertEqual(decoded.data.first?.id, "qwen3.8-flash-next-hybrid")
    }

    func testChatCompletionJSONAndSSEStreaming() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, maxTok in
                XCTAssertTrue(prompt.contains("user: hi"))
                XCTAssertEqual(maxTok, 16)
                return ("hello", 2, 1)
            }
        )
        let req = OpenAIChatCompletionRequest(
            model: "qwen3.8-flash-next-hybrid",
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 16,
            stream: false
        )
        let res = router.handle(method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(req))
        XCTAssertEqual(res.statusCode, 200)
        XCTAssertEqual(res.contentType, "application/json")
        XCTAssertTrue(String(data: res.body, encoding: .utf8)?.contains("\"content\":\"hello\"") == true)

        let streamReq = OpenAIChatCompletionRequest(
            model: "qwen3.8-flash-next-hybrid",
            messages: [OpenAIChatMessage(role: "user", content: "hi")],
            maxTokens: 16,
            stream: true
        )
        let streamRes = router.handle(method: "POST", path: "/v1/chat/completions", body: try JSONEncoder().encode(streamReq))
        XCTAssertEqual(streamRes.statusCode, 200)
        XCTAssertEqual(streamRes.contentType, "text/event-stream")
        let sse = String(data: streamRes.body, encoding: .utf8) ?? ""
        XCTAssertTrue(sse.contains("data: [DONE]"))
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
        DispatchQueue.global(qos: .userInitiated).async {
            try? server.acceptOne()
            exp.fulfill()
        }
        let url = URL(string: "http://127.0.0.1:\(server.port)/v1/models")!
        let data = try Data(contentsOf: url)
        wait(for: [exp], timeout: 5.0)
        let decoded = try JSONDecoder().decode(OpenAIModelList.self, from: data)
        XCTAssertEqual(decoded.data.first?.id, "qwen3.8-flash-next-hybrid")
    }
}
