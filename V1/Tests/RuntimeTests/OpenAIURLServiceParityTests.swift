import Foundation
import XCTest
@testable import CLI
@testable import Runtime

/// The OpenAI / Anthropic URL API is built by one factory for every served
/// model. These tests exercise that unified path with a Mistral 5 Nano adapter
/// and with a Qwen-style constrained adapter.
final class OpenAIURLServiceParityTests: XCTestCase {
    private let bareCall = "I'll run it.shell{\"command\":\"echo hi\"}"
    private let toolJSON =
        """
        {"type":"function","function":{"name":"shell","parameters":{
          "type":"object","properties":{"command":{"type":"string"}},
          "required":["command"]}}}
        """

    private final class PromptBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: String?

        func set(_ value: String) {
            lock.lock()
            stored = value
            lock.unlock()
        }

        var value: String? {
            lock.lock()
            defer { lock.unlock() }
            return stored
        }
    }

    private func tempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-url-service-\(UUID().uuidString)", isDirectory: true)
    }

    private func toolDefinition() throws -> SendableJSON {
        try XCTUnwrap(SendableJSON.parse(toolJSON))
    }

    private func mistralAdapter(
        countPromptTokens: ((String) -> Int)? = nil,
        generate: @escaping (
            String, [OpenAIMediaAttachment], Int,
            @escaping (OpenAIGeneratedDelta) throws -> Void
        ) throws -> OpenAIGenerationResult
    ) -> OpenAIURLModelAdapter {
        OpenAIURLModelAdapter(
            modelID: "mistral-5-nano",
            modelCapabilities: OpenAIModelCapabilities(
                vision: false, video: false, pdf: false, tools: true,
                reasoning: true, temperature: true, contextWindow: 262_144),
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                try Mistral5NanoServeCommand.encodeChatPrompt(
                    messages: messages, options: options)
            },
            applySampling: { _ in },
            generateTextWithEvents: generate,
            tokenizePrompt: { prompt in
                Array(repeating: 1, count: max(1, prompt.count / 4))
            },
            countPromptTokens: countPromptTokens ?? { prompt in
                max(1, (prompt.count + 3) / 4)
            },
            toolCallPrefill: { plan in
                plan.requiresToolCall ? "<tool_call>\n" : nil
            },
            embedsToolCallPrefillInPrompt: true,
            supportedReasoningEfforts: Mistral5NanoSamplingPolicy.supportedReasoningEfforts,
            promptFormatterHandlesAttachments: true
        )
    }

    private func textRouter(_ text: String, box: PromptBox? = nil) -> OpenAIClusterRouter {
        let adapter = mistralAdapter { prompt, _, _, _ in
            box?.set(prompt)
            return OpenAIGenerationResult(
                text: text, promptTokens: 7, completionTokens: 5, finishReason: .stop)
        }
        return OpenAIURLService.makeRouter(
            adapter: adapter, metricsDirectory: tempDirectory())
    }

    private func streamingRouter(pieces: [String]) -> OpenAIClusterRouter {
        let text = pieces.joined()
        let adapter = mistralAdapter { _, _, _, emit in
            for piece in pieces { try emit(OpenAIGeneratedDelta(text: piece)) }
            return OpenAIGenerationResult(
                text: text, promptTokens: 7, completionTokens: 5, finishReason: .stop)
        }
        return OpenAIURLService.makeRouter(
            adapter: adapter, metricsDirectory: tempDirectory())
    }

    private func object(_ response: OpenAIHTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    func testMistralForcedToolChoiceKeepsWirePromptAndRecoversCall() throws {
        let box = PromptBox()
        let continuedCall =
            "{\"name\":\"shell\",\"arguments\":{\"command\":\"echo hi\"}}\n</tool_call>"
        let router = textRouter(continuedCall, box: box)
        let body = Data(
            """
            {"model":"mistral-5-nano","messages":[{"role":"user","content":"run"}],
             "tools":[\(toolJSON)],"tool_choice":"required"}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        let root = try object(response)
        let choice = try XCTUnwrap((root["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "")
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual(function["name"] as? String, "shell")
        XCTAssertEqual(function["arguments"] as? String, "{\"command\":\"echo hi\"}")

        let prompt = try XCTUnwrap(box.value)
        XCTAssertTrue(prompt.hasPrefix(Mistral5NanoServeCommand.chatPrefix), prompt)
        let suffix = String(prompt.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
        let data = try XCTUnwrap(Data(base64Encoded: suffix))
        let payload = try JSONDecoder().decode(MistralServeChatPayload.self, from: data)
        XCTAssertEqual(payload.messages.first?.role, "system")
        XCTAssertTrue(
            payload.messages.first?.content.contains("You must call one of the available tools") ?? false)
        XCTAssertEqual(payload.assistantPrefill, "<tool_call>\n")
        XCTAssertFalse(suffix.contains("<function="), suffix)
    }

    func testMistralChatStreamingRecoversBareToolCall() throws {
        var written: [String] = []
        let router = streamingRouter(pieces: ["I'll run it.", "shell{\"command\":\"echo hi\"}"])
        let body = Data(
            """
            {"model":"mistral-5-nano","stream":true,
             "messages":[{"role":"user","content":"run"}],"tools":[\(toolJSON)]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body,
            streamEventWriter: { written.append(String(decoding: $0, as: UTF8.self)) })
        XCTAssertEqual(response.statusCode, 200)
        let stream = written.joined()
        XCTAssertTrue(stream.contains("\"finish_reason\":\"tool_calls\""), stream)
        XCTAssertTrue(stream.contains("\"name\":\"shell\""), stream)
        XCTAssertFalse(stream.contains("shell{"), stream)
    }

    func testMistralResponsesAndAnthropicToolCallParity() throws {
        let router = textRouter(bareCall)
        let responsesBody = Data(
            """
            {"model":"mistral-5-nano","input":"run",
             "tools":[{"type":"function","name":"shell",
               "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                 "required":["command"]}}]}
            """.utf8)
        let responses = router.handle(
            method: "POST", path: "/v1/responses", body: responsesBody)
        XCTAssertEqual(responses.statusCode, 200)
        let responsesRoot = try object(responses)
        let output = try XCTUnwrap(responsesRoot["output"] as? [[String: Any]])
        let functionCall = try XCTUnwrap(
            output.first { $0["type"] as? String == "function_call" })
        XCTAssertEqual(functionCall["name"] as? String, "shell")
        XCTAssertEqual(functionCall["arguments"] as? String, "{\"command\":\"echo hi\"}")
        XCTAssertFalse(String(describing: responsesRoot["output"]).contains("shell{"))

        let messagesBody = Data(
            """
            {"model":"mistral-5-nano","max_tokens":32,
             "messages":[{"role":"user","content":"run"}],
             "tools":[{"name":"shell","description":"run",
               "input_schema":{"type":"object","properties":{"command":{"type":"string"}},
                 "required":["command"]}}]}
            """.utf8)
        let messages = router.handle(
            method: "POST", path: "/v1/messages", body: messagesBody)
        XCTAssertEqual(messages.statusCode, 200)
        let messagesRoot = try object(messages)
        XCTAssertEqual(messagesRoot["model"] as? String, "mistral-5-nano")
        XCTAssertEqual(messagesRoot["stop_reason"] as? String, "tool_use")
        let content = try XCTUnwrap(messagesRoot["content"] as? [[String: Any]])
        let toolUse = try XCTUnwrap(content.first { $0["type"] as? String == "tool_use" })
        XCTAssertEqual(toolUse["name"] as? String, "shell")
        let input = try XCTUnwrap(toolUse["input"] as? [String: Any])
        XCTAssertEqual(input["command"] as? String, "echo hi")
        XCTAssertFalse(String(describing: messagesRoot["content"]).contains("shell{"))
    }

    func testMistralStreamingResponsesAndAnthropicToolCallParity() throws {
        let router = streamingRouter(pieces: ["I'll run it.", "shell{\"command\":\"echo hi\"}"])
        var responsesWritten = Data()
        let responsesBody = Data(
            """
            {"model":"mistral-5-nano","input":"run","stream":true,
             "tools":[{"type":"function","name":"shell",
               "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                 "required":["command"]}}]}
            """.utf8)
        let responses = router.handle(
            method: "POST", path: "/v1/responses", body: responsesBody,
            streamEventWriter: { responsesWritten.append($0) })
        XCTAssertEqual(responses.statusCode, 200)
        let responsesStream = String(decoding: responsesWritten, as: UTF8.self)
        XCTAssertTrue(
            responsesStream.contains("response.function_call_arguments.delta"), responsesStream)
        XCTAssertTrue(responsesStream.contains("\"name\":\"shell\""), responsesStream)
        XCTAssertFalse(responsesStream.contains("shell{"), responsesStream)

        var messagesWritten = Data()
        let messagesBody = Data(
            """
            {"model":"mistral-5-nano","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"run"}],
             "tools":[{"name":"shell","description":"run",
               "input_schema":{"type":"object","properties":{"command":{"type":"string"}},
                 "required":["command"]}}]}
            """.utf8)
        let messages = router.handle(
            method: "POST", path: "/v1/messages", body: messagesBody,
            streamEventWriter: { messagesWritten.append($0) })
        XCTAssertEqual(messages.statusCode, 200)
        let messagesStream = String(decoding: messagesWritten, as: UTF8.self)
        XCTAssertTrue(messagesStream.contains("\"stop_reason\":\"tool_use\""), messagesStream)
        XCTAssertTrue(messagesStream.contains("\"name\":\"shell\""), messagesStream)
        XCTAssertFalse(messagesStream.contains("shell{"), messagesStream)
    }

    func testMistralReasoningEffortLowHighMax() throws {
        for (requested, expected) in [
            ("low", "low"), ("high", "high"), ("max", "max"),
        ] {
            let box = PromptBox()
            let router = textRouter("ok", box: box)
            let body = Data(
                """
                {"model":"mistral-5-nano","messages":[{"role":"user","content":"hi"}],
                 "reasoning_effort":"\(requested)","max_tokens":8}
                """.utf8)
            let response = router.handle(
                method: "POST", path: "/v1/chat/completions", body: body)
            XCTAssertEqual(response.statusCode, 200, requested)
            let prompt = try XCTUnwrap(box.value)
            let suffix = String(prompt.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
            let data = try XCTUnwrap(Data(base64Encoded: suffix))
            let payload = try JSONDecoder().decode(MistralServeChatPayload.self, from: data)
            XCTAssertEqual(payload.reasoningEffort, expected, requested)
        }
    }

    func testMistralCountTokensAndModelRoutes() throws {
        let adapter = mistralAdapter(countPromptTokens: { _ in 42 }) { _, _, _, _ in
            OpenAIGenerationResult(
                text: "ok", promptTokens: 42, completionTokens: 1, finishReason: .stop)
        }
        let router = OpenAIURLService.makeRouter(
            adapter: adapter, metricsDirectory: tempDirectory())
        let messagesCount = router.handle(
            method: "POST", path: "/v1/messages/count_tokens",
            body: Data(
                """
                {"model":"mistral-5-nano","messages":[{"role":"user","content":"hello"}]}
                """.utf8))
        XCTAssertEqual(messagesCount.statusCode, 200)
        let messagesCountRoot = try object(messagesCount)
        XCTAssertEqual(messagesCountRoot["input_tokens"] as? Int, 42)

        let responsesCount = router.handle(
            method: "POST", path: "/v1/responses/input_tokens",
            body: Data(
                """
                {"model":"mistral-5-nano","input":"hello"}
                """.utf8))
        XCTAssertEqual(responsesCount.statusCode, 200)
        let responsesCountRoot = try object(responsesCount)
        XCTAssertEqual(responsesCountRoot["input_tokens"] as? Int, 42)

        let model = router.handle(
            method: "GET", path: "/v1/models/mistral-5-nano", body: Data())
        XCTAssertEqual(model.statusCode, 200)
        let modelRoot = try object(model)
        XCTAssertEqual(modelRoot["id"] as? String, "mistral-5-nano")
        let capabilities = try XCTUnwrap(modelRoot["capabilities"] as? [String: Any])
        XCTAssertEqual(capabilities["reasoning_efforts"] as? [String], ["low", "high", "max"])
        let wrongModel = router.handle(
            method: "GET", path: "/v1/models/qwen3.8-flash-next", body: Data())
        XCTAssertEqual(wrongModel.statusCode, 404)
    }

    func testFactoryAppliesCommonHooksAndModelToolPrefill() throws {
        var constraintValues: [GenerationConstraint?] = []
        var promptCacheValues: [Bool?] = []
        let adapter = mistralAdapter { _, _, _, _ in
            OpenAIGenerationResult(
                text: "ok", promptTokens: 1, completionTokens: 1, finishReason: .stop)
        }
        var configured = adapter
        configured.applyConstraint = { constraintValues.append($0) }
        configured.supportsTokenConstraints = true
        configured.applyPromptCache = { promptCacheValues.append($0) }
        let router = OpenAIURLService.makeRouter(
            adapter: configured, metricsDirectory: tempDirectory())
        XCTAssertTrue(router.supportsTokenConstraints)
        XCTAssertNotNil(router.countPromptTokens)
        XCTAssertNotNil(router.tokenizePrompt)
        XCTAssertEqual(router.countPromptTokens?("hello"), adapter.countPromptTokens?("hello"))
        router.applyPromptCache?(true)
        XCTAssertEqual(promptCacheValues, [true])

        let tool = try toolDefinition()
        let requiredPlan = try ToolChoicePlan.openAI(
            .string("required"), tools: [tool], parallel: nil)
        XCTAssertEqual(router.toolCallPrefill(requiredPlan), "<tool_call>\n")
        XCTAssertTrue(router.embedsToolCallPrefillInPrompt)

        let qwenAdapter = OpenAIURLModelAdapter(
            modelID: OpenAIModelIdentity.current,
            modelCapabilities: OpenAIModelCapabilities(tools: true, contextWindow: 262_144),
            readinessCheck: { true },
            chatPromptFormatter: { _, _ in "prompt" },
            generateTextWithEvents: { _, _, _, _ in
                OpenAIGenerationResult(
                    text: "ok", promptTokens: 1, completionTokens: 1, finishReason: .stop)
            },
            applyConstraint: { constraintValues.append($0) },
            supportsTokenConstraints: true)
        let qwenRouter = OpenAIURLService.makeRouter(
            adapter: qwenAdapter, metricsDirectory: tempDirectory())
        XCTAssertEqual(
            qwenRouter.toolCallPrefill(requiredPlan),
            "<tool_call>\n<function=")
        XCTAssertTrue(qwenRouter.supportsTokenConstraints)
        qwenRouter.applyConstraint(nil)
        XCTAssertEqual(constraintValues.count, 1)
    }

    func testUniversalTTDDSystemPromptAppliedAcrossAllModelsAndEndpoints() throws {
        let mistralBox = PromptBox()
        let mistralRouter = textRouter("ok", box: mistralBox)

        // 1. Mistral `/v1/chat/completions` with a client system prompt preserves both with TTDD first:
        let chatBody = Data(
            """
            {"model":"mistral-5-nano",
             "messages":[{"role":"system","content":"Client workspace note."},
                         {"role":"user","content":"hello"}],
             "max_tokens":8}
            """.utf8)
        let chatResp = mistralRouter.handle(
            method: "POST", path: "/v1/chat/completions", body: chatBody)
        XCTAssertEqual(chatResp.statusCode, 200)
        let mistralWire = try XCTUnwrap(mistralBox.value)
        let suffix = String(mistralWire.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
        let payload = try JSONDecoder().decode(
            MistralServeChatPayload.self,
            from: try XCTUnwrap(Data(base64Encoded: suffix))
        )
        let firstSys = try XCTUnwrap(payload.messages.first)
        XCTAssertEqual(firstSys.role, "system")
        XCTAssertTrue(firstSys.content.hasPrefix(TTDDSystemPrompt.defaultPrompt))
        XCTAssertTrue(firstSys.content.hasSuffix("Client workspace note."))

        // 2. Qwen `/v1/responses` and `/v1/messages` also receive the exact same TTDD system prompt,
        //    and idempotently avoid duplicating it if already present:
        let qwenCaptured = PromptBox()
        let qwenAdapter = OpenAIURLModelAdapter(
            modelID: OpenAIModelIdentity.current,
            modelCapabilities: OpenAIModelCapabilities(tools: true, contextWindow: 262_144),
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map { "\($0.role):\($0.content)" }.joined(separator: "\n---\n")
            },
            generateTextWithEvents: { prompt, _, _, _ in
                qwenCaptured.set(prompt)
                return OpenAIGenerationResult(
                    text: "ok", promptTokens: 16, completionTokens: 1, finishReason: .stop)
            }
        )
        let qwenRouter = OpenAIURLService.makeRouter(
            adapter: qwenAdapter, metricsDirectory: tempDirectory())

        let anthropicBody = Data(
            """
            {"model":"\(OpenAIModelIdentity.current)","max_tokens":8,
             "messages":[{"role":"user","content":"ping"}]}
            """.utf8)
        let anthropicResp = qwenRouter.handle(
            method: "POST", path: "/v1/messages", body: anthropicBody)
        XCTAssertEqual(anthropicResp.statusCode, 200)
        let qwenPrompt = try XCTUnwrap(qwenCaptured.value)
        XCTAssertTrue(qwenPrompt.hasPrefix("system:\(TTDDSystemPrompt.defaultPrompt)"))

        // Idempotency check when TTDDSystemPrompt is already present:
        let preInjected = TTDDSystemPrompt.inject(
            into: [OpenAIChatMessage(role: "user", content: "ping")]
        )
        let doubleInjected = TTDDSystemPrompt.inject(into: preInjected)
        XCTAssertEqual(preInjected, doubleInjected)
    }

    func testFourParallelMixedOpenAIAndAnthropicSessionsRunConcurrentlyWithoutSerializationOrConstraintRaces() throws {
        // Thread-local constraint & sampling storage matching `MistralServeConstraintTLS` / `MistralServeSamplingTLS`:
        final class ConstraintWrapper {
            let value: GenerationConstraint
            init(_ value: GenerationConstraint) { self.value = value }
        }
        let tlsConstraintKey = "TestParallelConstraintTLS"
        let tlsSamplingKey = "TestParallelSamplingTLS"

        final class BarrierTracker: @unchecked Sendable {
            private let lock = NSLock()
            private var active = 0
            private var peak = 0
            private var totalEntered = 0
            private let targetParty: Int
            private let allArrived = DispatchSemaphore(value: 0)
            var sawConstraintBySession: [String: Bool] = [:]

            init(targetParty: Int) {
                self.targetParty = targetParty
            }

            func enterAndAwaitPeers(sessionTag: String, hasConstraint: Bool) -> Bool {
                lock.lock()
                active += 1
                totalEntered += 1
                if active > peak { peak = active }
                sawConstraintBySession[sessionTag] = hasConstraint
                let reached = (totalEntered == targetParty)
                lock.unlock()

                if reached {
                    for _ in 0..<targetParty {
                        allArrived.signal()
                    }
                }
                // If `ProtocolAdapters.generate` still held `sessionLock` when `serializeGeneration == false`,
                // Anthropic `/v1/messages` and OpenAI `/v1/responses` would block and this 3s barrier would fail!
                return allArrived.wait(timeout: .now() + 3.0) == .success
            }

            func leave() {
                lock.lock()
                active -= 1
                lock.unlock()
            }

            var peakActive: Int {
                lock.lock()
                defer { lock.unlock() }
                return peak
            }

            func constraintObserved(for tag: String) -> Bool? {
                lock.lock()
                defer { lock.unlock() }
                return sawConstraintBySession[tag]
            }
        }

        let tracker = BarrierTracker(targetParty: 4)
        let adapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano",
            modelCapabilities: OpenAIModelCapabilities(
                vision: true, video: true, pdf: true,
                tools: true, reasoning: true, temperature: true,
                contextWindow: 1_048_576
            ),
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                try Mistral5NanoServeCommand.encodeChatPrompt(messages: messages, options: options)
            },
            applySampling: { cfg in
                Thread.current.threadDictionary[tlsSamplingKey] = cfg
            },
            generateTextWithEvents: { prompt, _, _, emit in
                let suffix = String(prompt.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
                let payload = try JSONDecoder().decode(
                    MistralServeChatPayload.self,
                    from: try XCTUnwrap(Data(base64Encoded: suffix))
                )
                let userMsg = payload.messages.last(where: { $0.role == "user" })?.content ?? "unknown"
                let activeConstraint = (Thread.current.threadDictionary[tlsConstraintKey] as? ConstraintWrapper)?.value
                let allFourSimultaneous = tracker.enterAndAwaitPeers(
                    sessionTag: userMsg,
                    hasConstraint: activeConstraint != nil
                )
                defer { tracker.leave() }
                guard allFourSimultaneous else {
                    throw OpenAIServerError.invalidRequest("4 parallel sessions failed to overlap (serialized!)")
                }

                if userMsg == "S2_ANTHROPIC_TOOL" {
                    let deltas = [
                        "<think>Checking node status.</think>",
                        "<tool_call>\n{\"name\":\"inspect_node\",\"arguments\":{\"node\":\"node1\"}}\n</tool_call>",
                    ]
                    for d in deltas {
                        try emit(OpenAIGeneratedDelta(text: d))
                    }
                    return OpenAIGenerationResult(
                        text: deltas.joined(),
                        promptTokens: 32,
                        completionTokens: 12,
                        finishReason: .stop
                    )
                } else if userMsg == "S4_OPENAI_TOOL" {
                    let deltas = [
                        "<tool_call>\n{\"name\":\"ping_cluster\",\"arguments\":{\"target\":\"ring\"}}\n</tool_call>"
                    ]
                    for d in deltas {
                        try emit(OpenAIGeneratedDelta(text: d))
                    }
                    return OpenAIGenerationResult(
                        text: deltas.joined(),
                        promptTokens: 28,
                        completionTokens: 10,
                        finishReason: .stop
                    )
                } else {
                    let chunks = ["<think>Plan for \(userMsg)</think>", "Reply-", userMsg]
                    for c in chunks {
                        try emit(OpenAIGeneratedDelta(text: c))
                    }
                    return OpenAIGenerationResult(
                        text: chunks.joined(),
                        promptTokens: 24,
                        completionTokens: 9,
                        finishReason: .stop
                    )
                }
            },
            toolCallPrefill: { plan in
                plan.requiresToolCall ? "<tool_call>\n" : nil
            },
            embedsToolCallPrefillInPrompt: true,
            supportedReasoningEfforts: Mistral5NanoSamplingPolicy.supportedReasoningEfforts,
            promptFormatterHandlesAttachments: true,
            applyConstraint: { constraint in
                if let constraint {
                    Thread.current.threadDictionary[tlsConstraintKey] = ConstraintWrapper(constraint)
                } else {
                    Thread.current.threadDictionary.removeObject(forKey: tlsConstraintKey)
                }
            },
            supportsTokenConstraints: true,
            serializeGeneration: false
        )

        let built = try OpenAIURLService.makeServer(
            host: "127.0.0.1",
            port: 0,
            adapter: adapter,
            metricsDirectory: tempDirectory(),
            enableCloudGateway: false
        )
        let server = built.server
        defer { server.stop() }
        Thread.detachNewThread {
            try? server.acceptConnections()
        }
        let baseURL = try XCTUnwrap(URL(string: "http://127.0.0.1:\(server.port)"))

        // Launch 4 simultaneous live HTTP requests across OpenAI Chat SSE, Anthropic Messages SSE (forced tool),
        // OpenAI Responses SSE, and OpenAI Chat SSE (forced tool) — verifying true 4-way concurrency and isolation:
        let group = DispatchGroup()
        let resLock = NSLock()
        nonisolated(unsafe) var outcomes: [String: (status: Int, body: String, error: String?)] = [:]

        func launchPOST(tag: String, path: String, headers: [String: String] = [:], jsonBody: String) {
            group.enter()
            Thread.detachNewThread {
                defer { group.leave() }
                var req = URLRequest(url: baseURL.appendingPathComponent(path))
                req.httpMethod = "POST"
                req.timeoutInterval = 10
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                for (k, v) in headers {
                    req.setValue(v, forHTTPHeaderField: k)
                }
                req.httpBody = Data(jsonBody.utf8)
                let sem = DispatchSemaphore(value: 0)
                nonisolated(unsafe) var status = 0
                nonisolated(unsafe) var text = ""
                nonisolated(unsafe) var errStr: String?
                let cfg = URLSessionConfiguration.ephemeral
                let sess = URLSession(configuration: cfg)
                let task = sess.dataTask(with: req) { data, resp, err in
                    status = (resp as? HTTPURLResponse)?.statusCode ?? 0
                    text = data.flatMap { String(data: $0, encoding: .utf8) } ?? ""
                    errStr = err?.localizedDescription
                    sem.signal()
                }
                task.resume()
                _ = sem.wait(timeout: .now() + 12)
                sess.finishTasksAndInvalidate()
                resLock.lock()
                outcomes[tag] = (status, text, errStr)
                resLock.unlock()
            }
        }

        // Session 1: OpenAI `/v1/chat/completions` streaming plain text (MUST NOT inherit tool constraint!)
        launchPOST(
            tag: "S1",
            path: "v1/chat/completions",
            jsonBody: """
            {"model":"mistral-5-nano","stream":true,"max_tokens":32,
             "messages":[{"role":"user","content":"S1_OPENAI_PLAIN"}]}
            """
        )
        // Session 2: Anthropic `/v1/messages` streaming with forced `tool_choice` (`constraint != nil`)
        launchPOST(
            tag: "S2",
            path: "v1/messages",
            headers: ["anthropic-version": "2023-06-01"],
            jsonBody: """
            {"model":"mistral-5-nano","stream":true,"max_tokens":64,
             "tools":[{"name":"inspect_node","description":"Inspect node","input_schema":{"type":"object","properties":{"node":{"type":"string"}},"required":["node"]}}],
             "tool_choice":{"type":"tool","name":"inspect_node"},
             "messages":[{"role":"user","content":"S2_ANTHROPIC_TOOL"}]}
            """
        )
        // Session 3: OpenAI `/v1/responses` streaming plain text (MUST NOT block on `sessionLock` or inherit constraint!)
        launchPOST(
            tag: "S3",
            path: "v1/responses",
            jsonBody: """
            {"model":"mistral-5-nano","stream":true,"max_output_tokens":32,
             "input":"S3_RESPONSES_PLAIN"}
            """
        )
        // Session 4: OpenAI `/v1/chat/completions` streaming with forced function `tool_choice` (`constraint != nil`)
        launchPOST(
            tag: "S4",
            path: "v1/chat/completions",
            jsonBody: """
            {"model":"mistral-5-nano","stream":true,"max_tokens":64,
             "tools":[{"type":"function","function":{"name":"ping_cluster","description":"Ping ring","parameters":{"type":"object","properties":{"target":{"type":"string"}},"required":["target"]}}}],
             "tool_choice":{"type":"function","function":{"name":"ping_cluster"}},
             "messages":[{"role":"user","content":"S4_OPENAI_TOOL"}]}
            """
        )

        XCTAssertEqual(group.wait(timeout: .now() + 15), .success, "4 parallel OpenAI+Anthropic HTTP sessions timed out")
        XCTAssertEqual(tracker.peakActive, 4, "All 4 OpenAI Chat, Responses, and Anthropic Messages sessions must execute in parallel")

        // Verify per-thread ConstraintTLS isolation (no cross-thread constraint leak or wipeout!):
        XCTAssertEqual(tracker.constraintObserved(for: "S1_OPENAI_PLAIN"), false)
        XCTAssertEqual(tracker.constraintObserved(for: "S2_ANTHROPIC_TOOL"), true)
        XCTAssertEqual(tracker.constraintObserved(for: "S3_RESPONSES_PLAIN"), false)
        XCTAssertEqual(tracker.constraintObserved(for: "S4_OPENAI_TOOL"), true)

        let s1 = try XCTUnwrap(outcomes["S1"])
        XCTAssertNil(s1.error)
        XCTAssertEqual(s1.status, 200)
        XCTAssertTrue(s1.body.contains("Reply-") && s1.body.contains("S1_OPENAI_PLAIN"), "S1 body: \(s1.body)")
        XCTAssertTrue(s1.body.contains("[DONE]"))

        let s2 = try XCTUnwrap(outcomes["S2"])
        XCTAssertNil(s2.error)
        XCTAssertEqual(s2.status, 200)
        XCTAssertTrue(s2.body.contains("tool_use"), "Anthropic S2 missing tool_use: \(s2.body)")
        XCTAssertTrue(s2.body.contains("inspect_node"))
        XCTAssertTrue(s2.body.contains("message_stop"))

        let s3 = try XCTUnwrap(outcomes["S3"])
        XCTAssertNil(s3.error)
        XCTAssertEqual(s3.status, 200)
        XCTAssertTrue(s3.body.contains("Reply-") && s3.body.contains("S3_RESPONSES_PLAIN"), "Responses S3 body: \(s3.body)")
        XCTAssertTrue(s3.body.contains("response.completed"))

        let s4 = try XCTUnwrap(outcomes["S4"])
        XCTAssertNil(s4.error)
        XCTAssertEqual(s4.status, 200)
        XCTAssertTrue(s4.body.contains("ping_cluster"), "OpenAI S4 missing tool_calls: \(s4.body)")
        XCTAssertTrue(s4.body.contains("\"finish_reason\":\"tool_calls\""))
    }
}
