import Foundation
import Mistral5Nano
import Runtime
import XCTest
@testable import CLI

/// Verifies the Mistral 5 Nano native thinking ladder (`low` / `high` / `max`)
/// is preserved through the unified URL API (Chat Completions, Responses,
/// Anthropic Messages) and advertised on `/v1/models`, while the standard
/// default remains `low`.
final class V3URLReasoningModesTests: XCTestCase {
    private final class PromptBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: String?
        func set(_ value: String?) {
            lock.lock(); stored = value; lock.unlock()
        }
        var value: String? {
            lock.lock(); defer { lock.unlock() }; return stored
        }
    }

    private func tempDirectory() -> URL {
        let root = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let dir = root.appending(
            path: "v3-url-reasoning-\(UUID().uuidString)", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func makeRouter(box: PromptBox? = nil) -> OpenAIClusterRouter {
        let adapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano",
            modelCapabilities: OpenAIModelCapabilities(
                vision: false, video: false, pdf: false, tools: true,
                reasoning: true,
                reasoningEfforts: Mistral5NanoSamplingPolicy.canonicalReasoningEfforts,
                temperature: true, contextWindow: 1_048_576),
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                let prompt = try Mistral5NanoServeCommand.encodeChatPrompt(
                    messages: messages, options: options)
                box?.set(prompt)
                return prompt
            },
            generateTextWithEvents: { _, _, _, _ in
                OpenAIGenerationResult(
                    text: "ok", promptTokens: 1, completionTokens: 1,
                    finishReason: .stop)
            },
            supportedReasoningEfforts: Mistral5NanoSamplingPolicy.supportedReasoningEfforts,
            promptFormatterHandlesAttachments: true)
        return OpenAIURLService.makeRouter(
            adapter: adapter, metricsDirectory: tempDirectory(),
            enableCloudGateway: false)
    }

    private func payloadEffort(_ prompt: String?) throws -> String {
        let prompt = try XCTUnwrap(prompt)
        XCTAssertTrue(prompt.hasPrefix(Mistral5NanoServeCommand.chatPrefix), prompt)
        let suffix = String(prompt.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
        let data = try XCTUnwrap(Data(base64Encoded: suffix))
        return try JSONDecoder().decode(MistralServeChatPayload.self, from: data).reasoningEffort
    }

    func testChatCompletionsPreservesLowHighMaxAndDefaultsToLow() throws {
        let cases: [(String?, String)] = [
            (nil, "low"),
            ("low", "low"),
            ("high", "high"),
            ("max", "max"),
        ]
        for (requested, expected) in cases {
            let box = PromptBox()
            let router = makeRouter(box: box)
            let effortField = requested.map { "\"reasoning_effort\":\"\($0)\"," } ?? ""
            let body = Data(
                """
                {"model":"mistral-5-nano","messages":[{"role":"user","content":"hi"}],
                 \(effortField)"max_tokens":8}
                """.utf8)
            let response = router.handle(
                method: "POST", path: "/v1/chat/completions", body: body)
            XCTAssertEqual(
                response.statusCode, 200,
                "\(requested ?? "default"): \(String(decoding: response.body, as: UTF8.self))")
            XCTAssertEqual(try payloadEffort(box.value), expected, requested ?? "default")
        }

        // Thinking-off stays on the standard low mode.
        let box = PromptBox()
        let router = makeRouter(box: box)
        let disabled = Data(
            """
            {"model":"mistral-5-nano","messages":[{"role":"user","content":"hi"}],
             "reasoning_effort":"max","enable_thinking":false,"max_tokens":8}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/chat/completions", body: disabled).statusCode,
            200)
        XCTAssertEqual(try payloadEffort(box.value), "low")
    }

    func testResponsesAndAnthropicMessagesPreserveLowHighMax() throws {
        for effort in ["low", "high", "max"] {
            let box = PromptBox()
            let router = makeRouter(box: box)
            let body = Data(
                """
                {"model":"mistral-5-nano","input":"hi",
                 "reasoning":{"effort":"\(effort)"},"max_output_tokens":8}
                """.utf8)
            let response = router.handle(method: "POST", path: "/v1/responses", body: body)
            XCTAssertEqual(
                response.statusCode, 200,
                "responses \(effort): \(String(decoding: response.body, as: UTF8.self))")
            XCTAssertEqual(try payloadEffort(box.value), effort, "responses \(effort)")

            let mbox = PromptBox()
            let mrouter = makeRouter(box: mbox)
            let message = Data(
                """
                {"model":"mistral-5-nano","max_tokens":8,
                 "output_config":{"effort":"\(effort)"},
                 "messages":[{"role":"user","content":"hi"}]}
                """.utf8)
            let mresp = mrouter.handle(method: "POST", path: "/v1/messages", body: message)
            XCTAssertEqual(
                mresp.statusCode, 200,
                "messages \(effort): \(String(decoding: mresp.body, as: UTF8.self))")
            XCTAssertEqual(try payloadEffort(mbox.value), effort, "messages \(effort)")
        }

        // Omitted effort defaults to standard low on both non-chat surfaces.
        let box = PromptBox()
        let router = makeRouter(box: box)
        let responses = Data(
            """
            {"model":"mistral-5-nano","input":"hi","max_output_tokens":8}
            """.utf8)
        XCTAssertEqual(
            router.handle(method: "POST", path: "/v1/responses", body: responses).statusCode, 200)
        XCTAssertEqual(try payloadEffort(box.value), "low")

        let mbox = PromptBox()
        let mrouter = makeRouter(box: mbox)
        let message = Data(
            """
            {"model":"mistral-5-nano","max_tokens":8,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        XCTAssertEqual(
            mrouter.handle(method: "POST", path: "/v1/messages", body: message).statusCode, 200)
        XCTAssertEqual(try payloadEffort(mbox.value), "low")
    }

    func testRemovedAliasesAreRejectedOnAllURLSurfaces() throws {
        let removed = ["medium", "xhigh", "off", "none", "disabled", "minimal"]
        for effort in removed {
            let chatRouter = makeRouter()
            let chatBody = Data(
                """
                {"model":"mistral-5-nano","messages":[{"role":"user","content":"hi"}],
                 "reasoning_effort":"\(effort)","max_tokens":8}
                """.utf8)
            let chat = chatRouter.handle(
                method: "POST", path: "/v1/chat/completions", body: chatBody)
            XCTAssertEqual(chat.statusCode, 400, "chat \(effort)")

            let responsesBody = Data(
                """
                {"model":"mistral-5-nano","input":"hi",
                 "reasoning":{"effort":"\(effort)"},"max_output_tokens":8}
                """.utf8)
            let responses = chatRouter.handle(
                method: "POST", path: "/v1/responses", body: responsesBody)
            XCTAssertEqual(responses.statusCode, 400, "responses \(effort)")

            let messagesBody = Data(
                """
                {"model":"mistral-5-nano","max_tokens":8,
                 "output_config":{"effort":"\(effort)"},
                 "messages":[{"role":"user","content":"hi"}]}
                """.utf8)
            let messages = chatRouter.handle(
                method: "POST", path: "/v1/messages", body: messagesBody)
            XCTAssertEqual(messages.statusCode, 400, "messages \(effort)")
        }
    }

    func testModelsEndpointAdvertisesCanonicalLowHighMaxEfforts() throws {
        let router = makeRouter()
        let response = router.handle(method: "GET", path: "/v1/models/mistral-5-nano", body: Data())
        XCTAssertEqual(response.statusCode, 200)
        let root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let capabilities = try XCTUnwrap(root["capabilities"] as? [String: Any])
        XCTAssertEqual(capabilities["reasoning"] as? Bool, true)
        XCTAssertEqual(capabilities["reasoning_efforts"] as? [String], ["low", "high", "max"])
    }
}
