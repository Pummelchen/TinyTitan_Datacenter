import Foundation
import XCTest
@testable import CLI
@testable import Runtime

/// Offline URL/command brute force. It exercises the router directly with a
/// fake generator, so no TTDD rank or model has to be running.
final class URLAPIErrorBruteForceTests: XCTestCase {
    private let model = "qwen3.8-flash-next"
    private let methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]

    private func router() -> OpenAIClusterRouter {
        OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
    }

    private func jsonObject(_ response: OpenAIHTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(
            JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    private func errorObject(
        _ response: OpenAIHTTPResponse, file: StaticString = #filePath, line: UInt = #line
    ) throws -> [String: Any] {
        let root = try jsonObject(response)
        guard let error = root["error"] as? [String: Any] else {
            XCTFail(
                "response must contain an error object: \(String(decoding: response.body, as: UTF8.self))",
                file: file, line: line)
            throw NSError(domain: "URLAPIErrorBruteForceTests", code: 1)
        }
        return error
    }

    private func assertFeedback(
        _ response: OpenAIHTTPResponse, expectedStatus: Int? = nil,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        if let expectedStatus {
            XCTAssertEqual(response.statusCode, expectedStatus, file: file, line: line)
        }
        let error = try errorObject(response, file: file, line: line)
        let code = try XCTUnwrap(error["code"] as? String, file: file, line: line)
        let message = try XCTUnwrap(error["message"] as? String, file: file, line: line)
        XCTAssertFalse(message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       file: file, line: line)
        XCTAssertTrue(code.hasPrefix("\(response.statusCode) - "), code, file: file, line: line)
        XCTAssertGreaterThan(code.count, "\(response.statusCode) - ".count, file: file, line: line)
    }

    // MARK: - Route inventory

    private struct Route {
        let path: String
        let methods: Set<String>
    }

    /// Every POST endpoint currently routed by the CLI, including the
    /// stateful subroutes. Paths carry concrete synthetic IDs so dynamic
    /// matching is exercised.
    private var routes: [Route] {
        [
            Route(path: "/v1/completions", methods: ["POST"]),
            Route(path: "/v1/chat/completions", methods: ["POST"]),
            Route(path: "/v1/responses", methods: ["POST"]),
            Route(path: "/v1/responses/compact", methods: ["POST"]),
            Route(path: "/v1/responses/input_tokens", methods: ["POST"]),
            Route(path: "/v1/responses/resp_missing/cancel", methods: ["POST"]),
            Route(path: "/v1/messages", methods: ["POST"]),
            Route(path: "/v1/messages/count_tokens", methods: ["POST"]),
            Route(path: "/v1/conversations", methods: ["POST"]),
            Route(path: "/v1/conversations/conv_missing", methods: ["GET", "POST", "DELETE"]),
            Route(path: "/v1/conversations/conv_missing/items", methods: ["GET", "POST"]),
            Route(path: "/v1/files", methods: ["GET", "POST"]),
            Route(path: "/v1/files/file_missing", methods: ["GET", "DELETE"]),
            Route(path: "/v1/vector_stores", methods: ["GET", "POST"]),
            Route(path: "/v1/vector_stores/vs_missing", methods: ["GET", "POST", "DELETE"]),
            Route(path: "/v1/vector_stores/vs_missing/files", methods: ["GET", "POST"]),
            Route(path: "/v1/vector_stores/vs_missing/search", methods: ["POST"]),
            Route(path: "/v1/vector_stores/vs_missing/file_batches", methods: ["GET", "POST"]),
            Route(
                path: "/v1/vector_stores/vs_missing/file_batches/batch_missing",
                methods: ["GET"]),
            Route(
                path: "/v1/vector_stores/vs_missing/file_batches/batch_missing/cancel",
                methods: ["POST"]),
            Route(
                path: "/v1/vector_stores/vs_missing/files/file_missing",
                methods: ["GET", "DELETE"]),
            Route(
                path: "/v1/vector_stores/vs_missing/files/file_missing/content",
                methods: ["GET"]),
            Route(path: "/v1/embeddings", methods: ["POST"]),
            Route(path: "/v1/images/generations", methods: ["POST"]),
            Route(path: "/v1/images/edits", methods: ["POST"]),
            // GET-only routes are included so wrong-method brute force covers
            // the complete URL surface, not only the POST subset.
            Route(path: "/health", methods: ["GET"]),
            Route(path: "/ready", methods: ["GET"]),
            Route(path: "/v1/models", methods: ["GET"]),
            Route(path: "/v1/models/model_missing", methods: ["GET"]),
            Route(path: "/v1/usage", methods: ["GET"]),
            Route(path: "/v1/usage/req_missing", methods: ["GET"]),
            Route(path: "/v1/chat/completions/chat_missing/messages", methods: ["GET"]),
            Route(path: "/v1/files/file_missing/content", methods: ["GET"]),
            Route(path: "/v1/responses/resp_missing", methods: ["GET", "DELETE"]),
            Route(path: "/v1/responses/resp_missing/input_items", methods: ["GET"]),
        ]
    }

    // MARK: - URLs

    func testEveryKnownPathRejectsUnsupportedMethodsWithFeedback() throws {
        let router = router()
        for route in routes {
            for method in methods where !route.methods.contains(method) {
                let response = router.handle(
                    method: method, path: route.path, body: Data())
                try assertFeedback(
                    response, expectedStatus: 405)
                XCTAssertEqual(
                    try errorObject(response)["code"] as? String,
                    "405 - method not supported")
            }
        }
    }

    func testEveryPostEndpointReturnsFeedbackForInvalidBody() throws {
        let router = router()
        for route in routes where route.methods.contains("POST") {
            let response = router.handle(
                method: "POST", path: route.path, body: Data("not json".utf8))
            XCTAssertGreaterThanOrEqual(
                response.statusCode, 400,
                "\(route.path) unexpectedly accepted invalid JSON")
            try assertFeedback(response)
        }
    }

    func testUnknownURLsReturnFeedback() throws {
        let router = router()
        for path in ["/v1/no-such-endpoint", "/v2/chat/completions", "/v1/chat/completions/extra"] {
            for method in methods {
                let response = router.handle(
                    method: method, path: path, body: Data())
                try assertFeedback(response, expectedStatus: 404)
                XCTAssertEqual(
                    try errorObject(response)["code"] as? String,
                    "404 - endpoint not found")
            }
        }
    }

    func testSpecificUnavailableAndUnsupportedResponsesAreExplained() throws {
        let router = router()
        let imageEdit = router.handle(
            method: "POST", path: "/v1/images/edits", body: Data("{}".utf8))
        try assertFeedback(imageEdit, expectedStatus: 501)
        XCTAssertEqual(
            try errorObject(imageEdit)["code"] as? String,
            "501 - image edits not supported")
        XCTAssertTrue(
            String(decoding: imageEdit.body, as: UTF8.self).contains("not supported"))

        let embeddings = router.handle(
            method: "POST", path: "/v1/embeddings", body: Data("{}".utf8))
        try assertFeedback(embeddings, expectedStatus: 503)
        XCTAssertEqual(
            try errorObject(embeddings)["code"] as? String,
            "503 - provider not configured")
        XCTAssertTrue(
            String(decoding: embeddings.body, as: UTF8.self).contains("not configured"))

        let missingModel = router.handle(
            method: "POST", path: "/v1/chat/completions",
            body: Data(
                #"{"model":"missing-model","messages":[{"role":"user","content":"hi"}]}"#.utf8))
        try assertFeedback(missingModel, expectedStatus: 404)
        XCTAssertEqual(
            try errorObject(missingModel)["code"] as? String, "404 - model not found")
        XCTAssertEqual(
            try errorObject(missingModel)["legacy_code"] as? String, "model_not_found")
    }

    // MARK: - Tool commands

    private var localToolTypes: [String] { ["function", "custom", "namespace", "tool_search"] }
    private var hostedToolTypes: [String] {
        [
            "web_search", "web_search_preview", "code_interpreter", "pdf_parsing",
            "web_extractor", "web_search_image", "image_search", "t2i_search",
            "i2i_search", "mcp", "file_search", "web_fetch", "web_fetch_20250910",
            "web_search_20250305",
        ]
    }
    private var anthropicServerToolTypes: [String] {
        [
            "tool_search_tool_regex_20251119",
            "tool_search_tool_bm25_20251119",
        ]
    }

    private func chatTool(_ type: String) -> [String: Any] {
        switch type {
        case "function":
            return ["type": "function", "function": [
                "name": "f", "parameters": ["type": "object"]
            ]]
        case "custom":
            return ["type": "custom", "custom": ["name": "f", "description": "f"]]
        case "namespace":
            return [
                "type": "namespace", "name": "ns",
                "tools": [[
                    "type": "function", "name": "f",
                    "parameters": ["type": "object"]
                ]]
            ]
        case "tool_search":
            return ["type": "tool_search", "execution": "client"]
        default:
            return ["type": type]
        }
    }

    private func responsesTool(_ type: String) -> [String: Any] {
        chatTool(type)
    }

    private func messagesTool(_ type: String) -> [String: Any] {
        if type == "function" {
            return [
                "name": "f", "description": "f",
                "input_schema": ["type": "object"]
            ]
        }
        if type.hasPrefix("tool_search_tool_") {
            return ["type": type, "name": "tool_search_tool_regex"]
        }
        return ["type": type]
    }

    private func chatBody(tools: [Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "model": model,
            "max_tokens": 8,
            "messages": [["role": "user", "content": "hi"]],
            "tools": tools,
        ])
    }

    private func responsesBody(tools: [Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "model": model,
            "max_output_tokens": 8,
            "input": "hi",
            "tools": tools,
        ])
    }

    private func messagesBody(tools: [Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "model": model,
            "max_tokens": 8,
            "messages": [["role": "user", "content": "hi"]],
            "tools": tools,
        ])
    }

    func testToolCommandMatrixReturnsSuccessOrMeaningfulFeedback() throws {
        let router = router()
        for type in localToolTypes + hostedToolTypes + anthropicServerToolTypes + ["bogus_command"] {
            for (path, makeBody, makeTool) in [
                ("/v1/chat/completions", chatBody, chatTool),
                ("/v1/responses", responsesBody, responsesTool),
                ("/v1/messages", messagesBody, messagesTool),
            ] {
                let response = router.handle(
                    method: "POST", path: path,
                    body: try makeBody([makeTool(type)]),
                    headers: ["anthropic-version": "2026-10-21"])
                if response.statusCode >= 400 {
                    try assertFeedback(response)
                }
            }
        }
    }

    func testUnsupportedToolAndToolChoiceFeedback() throws {
        let router = router()
        for type in ["bogus_command", "realtime", "audio", "computer_use"] {
            for (path, makeBody) in [
                ("/v1/chat/completions", chatBody),
                ("/v1/responses", responsesBody),
            ] {
                let response = router.handle(
                    method: "POST", path: path,
                    body: try makeBody([chatTool(type)]))
                try assertFeedback(response, expectedStatus: 400)
                XCTAssertEqual(
                    try errorObject(response)["code"] as? String,
                    "400 - unsupported tool")
                XCTAssertTrue(
                    String(decoding: response.body, as: UTF8.self)
                        .contains("unsupported tool"))
            }
        }

        let invalidChoices: [String] = [
            #"{"type":"bogus"}"#,
            #"{"type":"allowed_tools","tools":[]}"#,
            #"{"type":"function","name":"missing"}"#,
        ]
        for choice in invalidChoices {
            let body = Data(
                """
                {"model":"\(model)","max_tokens":8,
                 "messages":[{"role":"user","content":"hi"}],
                 "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
                 "tool_choice":\(choice)}
                """.utf8)
            let response = router.handle(
                method: "POST", path: "/v1/chat/completions", body: body)
            try assertFeedback(response, expectedStatus: 400)
        }

        for choice in [#""bogus""#, #"{"type":"bogus"}"#, #"{"type":"tool","name":"missing"}"#] {
            let body = Data(
                """
                {"model":"\(model)","max_tokens":8,
                 "messages":[{"role":"user","content":"hi"}],
                 "tools":[{"name":"f","input_schema":{"type":"object"}}],
                 "tool_choice":\(choice)}
                """.utf8)
            let response = router.handle(
                method: "POST", path: "/v1/messages", body: body,
                headers: ["anthropic-version": "2026-10-21"])
            try assertFeedback(response, expectedStatus: 400)
        }
    }

    func testMalformedToolDeclarationsReturnFeedback() throws {
        let router = router()
        let declarations: [Any] = [
            42,
            "function",
            [String: Any](),
            ["type": "function"],
            ["type": "function", "function": [String: Any]()],
        ]
        for declaration in declarations {
            for (path, body) in [
                ("/v1/chat/completions", try chatBody(tools: [declaration])),
                ("/v1/responses", try responsesBody(tools: [declaration])),
                ("/v1/messages", try messagesBody(tools: [declaration])),
            ] {
                let response = router.handle(
                    method: "POST", path: path, body: body,
                    headers: ["anthropic-version": "2026-10-21"])
                if response.statusCode >= 400 {
                    try assertFeedback(response)
                }
            }
        }
    }
}
