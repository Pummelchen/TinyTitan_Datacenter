import Foundation
import XCTest
@testable import CLI
@testable import Runtime

/// Route-level coverage for the malformed Qwen tool-call shape that ended an
/// OpenCode session before commit 006718e8. Every URL surface that accepts
/// tools must recover the function name and arguments instead of returning the
/// XML as answer text.
final class URLAPIToolCallRecoveryTests: XCTestCase {
    private let malformedCall = """
        <tool_call>
        <parameter=shell>
        <parameter=command>
        echo hi
        </parameter>
        </function>
        </tool_call>
        """

    private func object(_ response: OpenAIHTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    private func router() -> OpenAIClusterRouter {
        OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in (self.malformedCall, 5, 7) })
    }

    private func eventsRouter() -> OpenAIClusterRouter {
        let pieces = [
            "<tool_call>\n<parameter=shell>\n",
            "<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call>",
        ]
        let text = pieces.joined()
        return OpenAIClusterRouter(
            readinessCheck: { true },
            generateTextWithEvents: { _, _, _, emit in
                for piece in pieces { try emit(OpenAIGeneratedDelta(text: piece)) }
                return OpenAIGenerationResult(
                    text: text, promptTokens: 5, completionTokens: 7,
                    finishReason: .stop)
            })
    }

    private let bareCall = "I'll keep the repository read-only.shell{\"command\":\"echo hi\"}"

    private func bareRouter() -> OpenAIClusterRouter {
        OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in (self.bareCall, 5, 7) })
    }

    private func bareEventsRouter() -> OpenAIClusterRouter {
        let pieces = [
            "I'll keep the repository read-only.shell{\"command\":\"echo ",
            "hi\"}",
        ]
        let text = pieces.joined()
        return OpenAIClusterRouter(
            readinessCheck: { true },
            generateTextWithEvents: { _, _, _, emit in
                for piece in pieces { try emit(OpenAIGeneratedDelta(text: piece)) }
                return OpenAIGenerationResult(
                    text: text, promptTokens: 5, completionTokens: 7,
                    finishReason: .stop)
            })
    }

    private let chatBody = Data(
        """
        {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"run"}],
         "tools":[{"type":"function","function":{"name":"shell",
           "parameters":{"type":"object","properties":{"command":{"type":"string"}},
             "required":["command"]}}}]}
        """.utf8)

    private let responsesBody = Data(
        """
        {"model":"qwen3.8-flash-next","input":"run",
         "tools":[{"type":"function","name":"shell",
           "parameters":{"type":"object","properties":{"command":{"type":"string"}},
             "required":["command"]}}]}
        """.utf8)

    private let messagesBody = Data(
        """
        {"model":"qwen3.8-flash-next","max_tokens":32,
         "messages":[{"role":"user","content":"run"}],
         "tools":[{"name":"shell","description":"run",
           "input_schema":{"type":"object","properties":{"command":{"type":"string"}},
             "required":["command"]}}]}
        """.utf8)

    func testChatCompletionsRecoversMalformedFunctionTag() throws {
        let response = router().handle(
            method: "POST", path: "/v1/chat/completions", body: chatBody)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        let choice = try XCTUnwrap((root["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertFalse(String(describing: message["content"]).contains("<tool_call>"))
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "shell")
        XCTAssertEqual(function["arguments"] as? String, "{\"command\":\"echo hi\"}")
    }

    func testChatCompletionsStreamRecoversMalformedFunctionTag() throws {
        var written: [String] = []
        let response = eventsRouter().handle(
            method: "POST", path: "/v1/chat/completions",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","stream":true,
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"type":"function","function":{"name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}}]}
                """.utf8),
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = written.joined()
        XCTAssertTrue(stream.contains("\"finish_reason\":\"tool_calls\""), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("<tool_call>"), stream)
    }

    func testResponsesRecoversMalformedFunctionTag() throws {
        let response = router().handle(
            method: "POST", path: "/v1/responses", body: responsesBody)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        let output = try XCTUnwrap(root["output"] as? [[String: Any]])
        let functionCall = try XCTUnwrap(
            output.first { $0["type"] as? String == "function_call" })
        XCTAssertEqual(functionCall["name"] as? String, "shell")
        XCTAssertEqual(functionCall["arguments"] as? String, "{\"command\":\"echo hi\"}")
        XCTAssertFalse(String(describing: root["output"]).contains("<tool_call>"))
    }

    func testResponsesStreamRecoversMalformedFunctionTag() throws {
        var written: Data = Data()
        let response = eventsRouter().handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","input":"run","stream":true,
                 "tools":[{"type":"function","name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}]}
                """.utf8),
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("response.function_call_arguments.delta"), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("<tool_call>"), stream)
    }

    func testMessagesRecoversMalformedFunctionTag() throws {
        let response = router().handle(
            method: "POST", path: "/v1/messages", body: messagesBody)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        XCTAssertEqual(root["stop_reason"] as? String, "tool_use")
        let content = try XCTUnwrap(root["content"] as? [[String: Any]])
        let toolUse = try XCTUnwrap(content.first { $0["type"] as? String == "tool_use" })
        XCTAssertEqual(toolUse["name"] as? String, "shell")
        let input = try XCTUnwrap(toolUse["input"] as? [String: Any])
        XCTAssertEqual(input["command"] as? String, "echo hi")
        XCTAssertFalse(String(describing: root["content"]).contains("<tool_call>"))
    }

    func testMessagesStreamRecoversMalformedFunctionTag() throws {
        var written: Data = Data()
        let response = eventsRouter().handle(
            method: "POST", path: "/v1/messages",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"name":"shell","description":"run",
                   "input_schema":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}]}
                """.utf8),
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"stop_reason\":\"tool_use\""), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("<tool_call>"), stream)
    }

    func testChatCompletionsRecoversBareMistralToolCall() throws {
        let response = bareRouter().handle(
            method: "POST", path: "/v1/chat/completions", body: chatBody)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        let choice = try XCTUnwrap((root["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "I'll keep the repository read-only.")
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "shell")
        XCTAssertEqual(function["arguments"] as? String, "{\"command\":\"echo hi\"}")
    }

    func testChatCompletionsStreamRecoversBareMistralToolCall() throws {
        var written: [String] = []
        let response = bareEventsRouter().handle(
            method: "POST", path: "/v1/chat/completions",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","stream":true,
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"type":"function","function":{"name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}}]}
                """.utf8),
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = written.joined()
        XCTAssertTrue(stream.contains("\"finish_reason\":\"tool_calls\""), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("shell{"), stream)
    }

    func testResponsesRecoversBareMistralToolCall() throws {
        let response = bareRouter().handle(
            method: "POST", path: "/v1/responses", body: responsesBody)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        let output = try XCTUnwrap(root["output"] as? [[String: Any]])
        let functionCall = try XCTUnwrap(
            output.first { $0["type"] as? String == "function_call" })
        XCTAssertEqual(functionCall["name"] as? String, "shell")
        XCTAssertEqual(functionCall["arguments"] as? String, "{\"command\":\"echo hi\"}")
        XCTAssertFalse(String(describing: root["output"]).contains("shell{"))
    }

    func testResponsesStreamRecoversBareMistralToolCall() throws {
        var written: Data = Data()
        let response = bareEventsRouter().handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","input":"run","stream":true,
                 "tools":[{"type":"function","name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}]}
                """.utf8),
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("response.function_call_arguments.delta"), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("shell{"), stream)
    }

    func testMessagesRecoversBareMistralToolCall() throws {
        let response = bareRouter().handle(
            method: "POST", path: "/v1/messages", body: messagesBody)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        XCTAssertEqual(root["stop_reason"] as? String, "tool_use")
        let content = try XCTUnwrap(root["content"] as? [[String: Any]])
        let toolUse = try XCTUnwrap(content.first { $0["type"] as? String == "tool_use" })
        XCTAssertEqual(toolUse["name"] as? String, "shell")
        let input = try XCTUnwrap(toolUse["input"] as? [String: Any])
        XCTAssertEqual(input["command"] as? String, "echo hi")
        XCTAssertFalse(String(describing: root["content"]).contains("shell{"))
    }

    func testMessagesStreamRecoversBareMistralToolCall() throws {
        var written: Data = Data()
        let response = bareEventsRouter().handle(
            method: "POST", path: "/v1/messages",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"name":"shell","description":"run",
                   "input_schema":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}]}
                """.utf8),
            streamEventWriter: { written.append($0) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = String(decoding: written, as: UTF8.self)
        XCTAssertTrue(stream.contains("\"stop_reason\":\"tool_use\""), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("shell{"), stream)
    }

    func testBracketlessToolCallWrapperRecoveredAcrossAllThreeURLAPIs() throws {
        let pieces = [
            "<think>I will avoid `<tool_call>` leaks.</think>",
            "I'll avoid repeating any credentials found in the wiki.tool_",
            "call{\"name\": \"shell\", \"arguments\": {\"command\": \"echo hi\"}}",
        ]
        let fullText = pieces.joined()
        let liveRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            generateTextWithEvents: { _, _, _, emit in
                for piece in pieces { try emit(OpenAIGeneratedDelta(text: piece)) }
                return OpenAIGenerationResult(
                    text: fullText, promptTokens: 12, completionTokens: 18,
                    finishReason: .stop)
            })

        // 1. OpenAI /v1/chat/completions (non-streaming + streaming + buffered tool_choice)
        let chatNonStream = liveRouter.handle(
            method: "POST", path: "/v1/chat/completions", body: chatBody)
        XCTAssertEqual(chatNonStream.statusCode, 200)
        let chatObj = try object(chatNonStream)
        let choice = try XCTUnwrap((chatObj["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let msg = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertEqual(
            msg["content"] as? String,
            "I'll avoid repeating any credentials found in the wiki.")
        let calls = try XCTUnwrap(msg["tool_calls"] as? [[String: Any]])
        XCTAssertEqual((calls.first?["function"] as? [String: Any])?["name"] as? String, "shell")

        var chatStreamText = ""
        var chatPrefillOpened = false
        let chatStream = liveRouter.handle(
            method: "POST", path: "/v1/chat/completions",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","stream":true,
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"type":"function","function":{"name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}}]}
                """.utf8),
            streamEventWriter: { chatStreamText += String(decoding: $0, as: UTF8.self) },
            streamPrefillOpenHandler: { chatPrefillOpened = true })
        XCTAssertEqual(chatStream.statusCode, 200)
        XCTAssertTrue(chatPrefillOpened)
        XCTAssertTrue(chatStreamText.contains("\"finish_reason\":\"tool_calls\""), chatStreamText)
        XCTAssertFalse(chatStreamText.contains("wiki.tool_call{"), chatStreamText)

        // Buffered streaming (`tool_choice: "required"`) must ALSO open SSE prefill keepalive upfront!
        var bufferedPrefillOpened = false
        var bufferedStreamText = ""
        let bufferedRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            generateTextWithEvents: { _, _, _, emit in
                let out = "tool_call{\"name\":\"shell\",\"arguments\":{\"command\":\"echo hi\"}}"
                try emit(OpenAIGeneratedDelta(text: out))
                return OpenAIGenerationResult(
                    text: out, promptTokens: 5, completionTokens: 9, finishReason: .stop)
            })
        bufferedRouter.toolCallPrefill = { _ in nil }
        let bufferedStream = bufferedRouter.handle(
            method: "POST", path: "/v1/chat/completions",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","stream":true,"tool_choice":"required",
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"type":"function","function":{"name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}}]}
                """.utf8),
            streamEventWriter: { bufferedStreamText += String(decoding: $0, as: UTF8.self) },
            streamPrefillOpenHandler: { bufferedPrefillOpened = true })
        XCTAssertEqual(bufferedStream.statusCode, 200)
        XCTAssertTrue(bufferedPrefillOpened)
        XCTAssertTrue(bufferedStreamText.contains("\"finish_reason\":\"tool_calls\""), bufferedStreamText)

        // 2. OpenAI /v1/responses (streaming)
        var respPrefillOpened = false
        var respStreamData = Data()
        let respStream = liveRouter.handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","input":"run","stream":true,
                 "tools":[{"type":"function","name":"shell",
                   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}]}
                """.utf8),
            streamEventWriter: { respStreamData.append($0) },
            streamPrefillOpenHandler: { respPrefillOpened = true })
        XCTAssertEqual(respStream.statusCode, 200)
        XCTAssertTrue(respPrefillOpened)
        let respSSE = String(decoding: respStreamData, as: UTF8.self)
        XCTAssertTrue(respSSE.contains("response.function_call_arguments.done"), respSSE)
        XCTAssertFalse(respSSE.contains("wiki.tool_call{"), respSSE)

        // 3. Anthropic /v1/messages (streaming)
        var msgPrefillOpened = false
        var msgStreamData = Data()
        let msgStream = liveRouter.handle(
            method: "POST", path: "/v1/messages",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
                 "messages":[{"role":"user","content":"run"}],
                 "tools":[{"name":"shell","description":"run",
                   "input_schema":{"type":"object","properties":{"command":{"type":"string"}},
                     "required":["command"]}}]}
                """.utf8),
            streamEventWriter: { msgStreamData.append($0) },
            streamPrefillOpenHandler: { msgPrefillOpened = true })
        XCTAssertEqual(msgStream.statusCode, 200)
        XCTAssertTrue(msgPrefillOpened)
        let msgSSE = String(decoding: msgStreamData, as: UTF8.self)
        XCTAssertTrue(msgSSE.contains("\"stop_reason\":\"tool_use\""), msgSSE)
        XCTAssertFalse(msgSSE.contains("wiki.tool_call{"), msgSSE)
    }
}
