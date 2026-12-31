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

    func testAssistantToolCallHistoryArgumentsReachTheTemplate() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-tool-history-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root, template: Self.toolHistoryTemplate)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let body = Data(
            """
            {"role":"assistant","content":"","tool_calls":[
              {"id":"call_1","type":"function",
               "function":{"name":"shell","arguments":"{\\\"command\\\":\\\"ls -la\\\"}"}}
            ]}
            """.utf8)
        let message = try JSONDecoder().decode(OpenAIChatMessage.self, from: body)
        let prompt = try tokenizer.formatChatPrompt(messages: [
            QwenChatMessage(
                role: "assistant", content: "", toolCalls: message.toolCalls)
        ])
        XCTAssertTrue(prompt.contains("<function=shell>"), prompt)
        XCTAssertTrue(prompt.contains("<parameter=command>ls -la</parameter>"), prompt)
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
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-byte-tokenizer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeByteLevelTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        // Partial UTF-8 byte tokens decode to a replacement character alone and
        // to the completed scalar once the following byte token arrives, so the
        // incremental window cannot be extended monotonically.
        let observed = [0, 1, 0, 1, 0, 1]
        var decoder = QwenIncrementalDetokenizer(tokenizer: tokenizer)
        XCTAssertNoThrow(try decoder.append(0))
        for token in observed.dropFirst() {
            XCTAssertNoThrow(try decoder.append(token))
        }
        XCTAssertEqual(decoder.text, tokenizer.decode(observed))
        XCTAssertEqual(try decoder.finish(), "")
    }

    func testNonMonotonicTokenStreamNeverFailsAndFinishesExact() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-byte-stream-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeByteLevelTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        // Long enough to exercise the rolling-window re-anchor as well as the
        // partial code-point hold-back.
        let observed = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        var decoder = QwenIncrementalDetokenizer(tokenizer: tokenizer)
        for token in observed {
            XCTAssertNoThrow(try decoder.append(token))
        }
        XCTAssertEqual(decoder.text, tokenizer.decode(observed, skipSpecialTokens: true))
        XCTAssertEqual(try decoder.finish(), "")
        XCTAssertEqual(decoder.text, tokenizer.decode(observed, skipSpecialTokens: true))
    }

    func testChatTemplateHonoursReasoningEffortAndThinkingSwitch() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-reasoning-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root, template: Self.reasoningTemplate)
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
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-openai-preserve-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root, template: Self.reasoningTemplate)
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

    func testTokenizerFallsBackToTokenizerCompatDirectory() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-qwen4-compat-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(
            at: root.appendingPathComponent("tokenizer-compat", isDirectory: true))
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let prompt = try tokenizer.formatChatPrompt(messages: [
            QwenChatMessage(role: "user", content: "a")
        ])
        XCTAssertEqual(prompt, "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n")
    }

    func testQwen4ProtocolSpecialTokensSurviveIncrementalDecoding() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-qwen4-tool-tokens-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(
            at: root,
            extraSpecialTokens: [
                (300, "<think>"), (301, "</think>"),
                (302, "<tool_call>"), (303, "</tool_call>"),
                (304, "<|im_end|>"),
            ])
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let ids = tokenizer.encode(
            "ok <think>plan</think>\n<tool_call>call</tool_call><|im_end|>")
        XCTAssertTrue(ids.contains(302))
        let expected = "ok <think>plan</think>\n<tool_call>call</tool_call>"
        XCTAssertEqual(tokenizer.decodeGenerated(ids), expected)
        XCTAssertEqual(tokenizer.decode(ids, skipSpecialTokens: true), "ok plan\ncall")
        var decoder = QwenIncrementalDetokenizer(tokenizer: tokenizer)
        for id in ids {
            XCTAssertNoThrow(try decoder.append(id))
        }
        XCTAssertEqual(decoder.text, expected)
        XCTAssertEqual(try decoder.finish(), "")
    }

    func testQwen4SpecialToolCallDecodesIntoTheExistingToolParser() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-qwen4-tool-parse-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(
            at: root,
            extraSpecialTokens: [
                (300, "<think>"), (301, "</think>"),
                (302, "<tool_call>"), (303, "</tool_call>"),
            ])
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let decoded = tokenizer.decodeGenerated(
            tokenizer.encode(
                "<tool_call>\n<function=lookup>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>"))
        let tool: SendableJSON = .object([
            "type": .string("function"),
            "function": .object([
                "name": .string("lookup"),
                "parameters": .object([
                    "type": .string("object"),
                    "properties": .object([
                        "value": .object(["type": .string("integer")])
                    ]),
                ]),
            ]),
        ])
        let parsed = QwenToolCallParser.parse(decoded, tools: [tool])
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "lookup")
        XCTAssertEqual(parsed.calls.first?.arguments, "{\"value\":42}")
    }

    func testQwen4ReasoningEffortMappingAndThinkingOff() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-qwen4-reasoning-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root, template: Self.qwen4ReasoningTemplate)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let messages = [QwenChatMessage(role: "user", content: "hi")]

        let defaultPrompt = try tokenizer.formatChatPrompt(messages: messages)
        XCTAssertTrue(defaultPrompt.contains("Reasoning effort is set to high."))
        let mediumPrompt = try tokenizer.formatChatPrompt(
            messages: messages, options: ChatTemplateOptions(reasoningEffort: "medium"))
        XCTAssertTrue(mediumPrompt.contains("Reasoning effort is set to high."))
        XCTAssertFalse(mediumPrompt.contains("set to medium"))
        let xhighPrompt = try tokenizer.formatChatPrompt(
            messages: messages, options: ChatTemplateOptions(reasoningEffort: "xhigh"))
        XCTAssertTrue(xhighPrompt.contains("Reasoning effort is set to xhigh."))

        let offPrompt = try tokenizer.formatChatPrompt(
            messages: messages,
            options: ChatTemplateOptions(enableThinking: false, reasoningEffort: "high"))
        XCTAssertTrue(offPrompt.contains("Reasoning effort is set to off."))
        XCTAssertFalse(offPrompt.contains("set to high"))
        XCTAssertTrue(offPrompt.hasSuffix("<|im_start|>assistant\n<think></think>"))
    }

    func testQwen38HighReasoningEffortMapsToXhigh() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-qwen38-high-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root, template: Self.reasoningTemplate)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let messages = [
            QwenChatMessage(role: "system", content: "Be brief."),
            QwenChatMessage(role: "user", content: "hi"),
        ]
        let highPrompt = try tokenizer.formatChatPrompt(
            messages: messages, options: ChatTemplateOptions(reasoningEffort: "high"))
        XCTAssertTrue(highPrompt.contains("Reasoning effort is set to xhigh"))
        let mediumPrompt = try tokenizer.formatChatPrompt(
            messages: messages, options: ChatTemplateOptions(reasoningEffort: "medium"))
        XCTAssertTrue(mediumPrompt.contains("Reasoning effort is set to medium"))
    }

    func testDeveloperMessagesRenderAsSystemTurns() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-developer-role-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let prompt = try tokenizer.formatChatPrompt(messages: [
            QwenChatMessage(role: "developer", content: "be careful"),
            QwenChatMessage(role: "user", content: "hi"),
        ])
        XCTAssertTrue(prompt.hasPrefix("<|im_start|>system\nbe careful<|im_end|>\n"))
        XCTAssertFalse(prompt.contains("<|im_start|>developer"))
    }

    func testOfficialQwen4TemplateRendersToolsReasoningAndSortedToolResults() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-qwen4-template-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let templateURL = try XCTUnwrap(
            Bundle.module.url(
                forResource: "qwen4-chat-template", withExtension: "jinja",
                subdirectory: "Fixtures"))
        let template = try String(contentsOf: templateURL, encoding: .utf8)
        try Self.makeTokenizerFixture(at: root, template: template)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let tool: SendableJSON = .object([
            "type": .string("function"),
            "function": .object([
                "name": .string("lookup"),
                "description": .string("Look up a record."),
                "parameters": .object([
                    "type": .string("object"),
                    "properties": .object([
                        "value": .object(["type": .string("string")])
                    ]),
                ]),
            ]),
        ])
        let calls: [SendableJSON] = [
            .object([
                "id": .string("call_1"), "type": .string("function"),
                "function": .object([
                    "name": .string("lookup"),
                    "arguments": .object(["value": .string("a")]),
                ]),
            ]),
            .object([
                "id": .string("call_2"), "type": .string("function"),
                "function": .object([
                    "name": .string("lookup"),
                    "arguments": .object(["value": .string("b")]),
                ]),
            ]),
        ]
        let prompt = try tokenizer.formatChatPrompt(
            messages: [
                QwenChatMessage(role: "user", content: "look both up"),
                QwenChatMessage(
                    role: "assistant", content: "", reasoningContent: "plan",
                    toolCalls: calls),
                QwenChatMessage(role: "tool", content: "second", toolCallID: "call_2"),
                QwenChatMessage(role: "tool", content: "first", toolCallID: "call_1"),
                QwenChatMessage(role: "user", content: "summarize"),
            ],
            options: ChatTemplateOptions(
                reasoningEffort: "high", tools: [tool]))
        XCTAssertTrue(prompt.contains("Reasoning effort is set to high."), prompt)
        XCTAssertTrue(prompt.contains("<tools>"), prompt)
        XCTAssertTrue(prompt.contains("<function=lookup>"), prompt)
        XCTAssertTrue(prompt.contains("<parameter=value>"), prompt)
        XCTAssertTrue(prompt.contains("<|im_start|>tool\n"), prompt)
        XCTAssertTrue(prompt.contains("<think>plan</think>"), prompt)
        let first = try XCTUnwrap(prompt.range(of: "first"))
        let second = try XCTUnwrap(prompt.range(of: "second"))
        XCTAssertLessThan(first.lowerBound, second.lowerBound, prompt)
        XCTAssertTrue(prompt.contains("<|im_start|>assistant\n<think>"), prompt)
    }

    func testXGrammarJSONSchemaMasksAllowedTokensAndStop() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-xgrammar-json-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 300, stopTokenIDs: [3, 6])
        let schema: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["x": .object(["type": .string("integer")])]),
            "required": .array([.string("x")]),
            "additionalProperties": .bool(false),
        ])
        let prepared = try engine.prepare(
            .structuredOutput(
                StructuredOutputSpec(jsonSchema: schema, strict: false)))
        let source = try prepared.makeSource()
        var mask = source.nextTokenMask()
        let openBrace = try XCTUnwrap(tokenizer.encode("{").first)
        let xToken = try XCTUnwrap(tokenizer.encode("x").first)
        XCTAssertTrue(Self.maskAllows(mask, token: openBrace))
        XCTAssertFalse(Self.maskAllows(mask, token: xToken))
        let ids = tokenizer.encode("{\"x\":42}")
        for id in ids {
            XCTAssertTrue(Self.maskAllows(mask, token: id), "rejected JSON token \(id)")
            source.acceptToken(id)
            mask = source.nextTokenMask()
        }
        XCTAssertTrue(
            Self.maskAllows(mask, token: 3) || Self.maskAllows(mask, token: 6),
            "the completed JSON grammar must allow a stop token")
    }

    func testXGrammarToolCallGrammarAcceptsPrefillAndTokens() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-xgrammar-tool-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 300, stopTokenIDs: [3, 6])
        let parameters: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["x": .object(["type": .string("integer")])]),
            "required": .array([.string("x")]),
            "additionalProperties": .bool(false),
        ])
        let prefill = "<tool_call>\n<function=lookup>\n"
        let prepared = try engine.prepare(
            .toolCalls(
                [GenerationToolCall(name: "lookup", parameters: parameters)],
                prefill: prefill, maxCalls: 1))
        let source = try prepared.makeSource()
        let full =
            prefill
            + "<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        let prefillIDs = tokenizer.encode(prefill)
        let fullIDs = tokenizer.encode(full)
        XCTAssertEqual(Array(fullIDs.prefix(prefillIDs.count)), prefillIDs)
        var mask = source.nextTokenMask()
        for id in fullIDs.dropFirst(prefillIDs.count) {
            XCTAssertTrue(Self.maskAllows(mask, token: id), "rejected tool token \(id)")
            source.acceptToken(id)
            mask = source.nextTokenMask()
        }
        XCTAssertTrue(
            Self.maskAllows(mask, token: 3) || Self.maskAllows(mask, token: 6),
            "the completed tool-call grammar must allow a stop token")
    }

    func testXGrammarNoParameterToolCallUsesPlainPrefixAndSuffix() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-xgrammar-empty-tool-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 300, stopTokenIDs: [3, 6])
        let prefill = "<tool_call>\n<function=ping>\n"
        let prepared = try engine.prepare(
            .toolCalls(
                [
                    GenerationToolCall(
                        name: "ping", parameters: .object(["type": .string("object")]))
                ],
                prefill: prefill, maxCalls: 1))
        let source = try prepared.makeSource()
        let full = "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        var mask = source.nextTokenMask()
        for id in tokenizer.encode(full).dropFirst(tokenizer.encode(prefill).count) {
            XCTAssertTrue(Self.maskAllows(mask, token: id), "rejected no-parameter token \(id)")
            source.acceptToken(id)
            mask = source.nextTokenMask()
        }
        XCTAssertTrue(
            Self.maskAllows(mask, token: 3) || Self.maskAllows(mask, token: 6),
            "the completed no-parameter tool grammar must allow a stop token")
    }

    func testXGrammarStructuredOrToolCallGrammarAcceptsBothArms() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-xgrammar-union-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 300, stopTokenIDs: [3, 6])
        let structuredSchema: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["ok": .object(["type": .string("boolean")])]),
            "required": .array([.string("ok")]),
            "additionalProperties": .bool(false),
        ])
        let parameters: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["x": .object(["type": .string("integer")])]),
            "required": .array([.string("x")]),
            "additionalProperties": .bool(false),
        ])
        let prepared = try engine.prepare(
            .structuredOrToolCalls(
                StructuredOutputSpec(jsonSchema: structuredSchema, strict: false),
                [GenerationToolCall(name: "lookup", parameters: parameters)], maxCalls: 1))
        let initial = try prepared.makeSource()
        let initialMask = initial.nextTokenMask()
        XCTAssertTrue(Self.maskAllows(initialMask, token: try XCTUnwrap(tokenizer.encode("{").first)))
        XCTAssertTrue(Self.maskAllows(initialMask, token: try XCTUnwrap(tokenizer.encode("<").first)))

        let jsonSource = try prepared.makeSource()
        var mask = jsonSource.nextTokenMask()
        for id in tokenizer.encode("{\"ok\":true}") {
            XCTAssertTrue(Self.maskAllows(mask, token: id), "rejected JSON token \(id)")
            jsonSource.acceptToken(id)
            mask = jsonSource.nextTokenMask()
        }
        XCTAssertTrue(Self.maskAllows(mask, token: 3) || Self.maskAllows(mask, token: 6))

        let toolSource = try prepared.makeSource()
        var toolMask = toolSource.nextTokenMask()
        let call =
            "<tool_call>\n<function=lookup>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        for id in tokenizer.encode(call) {
            XCTAssertTrue(Self.maskAllows(toolMask, token: id), "rejected tool token \(id)")
            toolSource.acceptToken(id)
            toolMask = toolSource.nextTokenMask()
        }
        XCTAssertTrue(Self.maskAllows(toolMask, token: 3) || Self.maskAllows(toolMask, token: 6))
    }

    func testXGrammarForcedToolGrammarAcceptsMultipleParallelCalls() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-xgrammar-parallel-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 300, stopTokenIDs: [3, 6])
        let parameters: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["x": .object(["type": .string("integer")])]),
            "required": .array([.string("x")]),
            "additionalProperties": .bool(false),
        ])
        let prefill = "<tool_call>\n<function=lookup>\n"
        let prepared = try engine.prepare(
            .toolCalls(
                [GenerationToolCall(name: "lookup", parameters: parameters)],
                prefill: prefill, maxCalls: 8))
        let source = try prepared.makeSource()
        let call =
            prefill + "<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>"
        let full = call + "\n" + call
        var mask = source.nextTokenMask()
        for id in tokenizer.encode(full).dropFirst(tokenizer.encode(prefill).count) {
            XCTAssertTrue(Self.maskAllows(mask, token: id), "rejected parallel token \(id)")
            source.acceptToken(id)
            mask = source.nextTokenMask()
        }
        XCTAssertTrue(
            Self.maskAllows(mask, token: 3) || Self.maskAllows(mask, token: 6),
            "the completed parallel tool grammar must allow a stop token")
    }

    func testGenerationConstraintSelectionAndToolFiltering() throws {
        let schema: SendableJSON = .object(["type": .string("object")])
        let structured = try XCTUnwrap(
            GenerationConstraint.make(
                structuredOutput: StructuredOutputSpec(jsonSchema: schema),
                tools: [], requiresToolCall: false, toolCallPrefill: nil,
                allowedToolNames: nil))
        XCTAssertEqual(structured, .structuredOutput(StructuredOutputSpec(jsonSchema: schema)))

        let tool: SendableJSON = .object([
            "type": .string("function"),
            "function": .object([
                "name": .string("lookup"),
                "parameters": .object(["type": .string("object")]),
            ]),
        ])
        XCTAssertEqual(
            GenerationConstraint.make(
                structuredOutput: StructuredOutputSpec(jsonSchema: schema),
                tools: [tool], requiresToolCall: false, toolCallPrefill: nil,
                allowedToolNames: nil),
            .structuredOrToolCalls(
                StructuredOutputSpec(jsonSchema: schema),
                [GenerationToolCall(
                    name: "lookup", parameters: .object(["type": .string("object")]))],
                maxCalls: 8),
            "structured output with auto tools must constrain both the JSON and tool-call arms")
        let forced = try XCTUnwrap(
            GenerationConstraint.make(
                structuredOutput: nil, tools: [tool], requiresToolCall: true,
                toolCallPrefill: "<tool_call>\n<function=lookup>\n",
                allowedToolNames: ["lookup"]))
        guard case .toolCalls(let calls, let prefill, _) = forced else {
            return XCTFail("forced tool choice did not produce a tool-call grammar")
        }
        XCTAssertEqual(calls.map(\.name), ["lookup"])
        XCTAssertEqual(prefill, "<tool_call>\n<function=lookup>\n")
    }

    func testXGrammarRejectsFatalFalseSchemaBeforeCompilation() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-xgrammar-invalid-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.makeTokenizerFixture(at: root)
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 300, stopTokenIDs: [3, 6])
        let falseSchema = StructuredOutputSpec(jsonSchema: .bool(false))
        XCTAssertThrowsError(try engine.prepare(.structuredOutput(falseSchema))) { error in
            guard case TokenConstraintError.unsupportedSchema = error else {
                return XCTFail("unexpected error: \(error)")
            }
        }
        let nested: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["x": .bool(false)]),
        ])
        XCTAssertThrowsError(
            try engine.prepare(
                .structuredOutput(StructuredOutputSpec(jsonSchema: nested)))
        ) { error in
            guard case TokenConstraintError.unsupportedSchema = error else {
                return XCTFail("unexpected error: \(error)")
            }
        }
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

    private static let toolHistoryTemplate = """
        {%- for message in messages -%}
        {%- if message.tool_calls is defined -%}
        {%- for tool_call in message.tool_calls -%}
        {%- if tool_call.function is defined -%}{%- set tool_call = tool_call.function -%}{%- endif -%}
        {{- '<function=' + tool_call.name + '>' -}}
        {%- if tool_call.arguments is defined and tool_call.arguments != '' -%}
        {%- for args_name, args_value in tool_call.arguments|items -%}
        {{- '<parameter=' + args_name + '>' -}}{{- args_value -}}{{- '</parameter>' -}}
        {%- endfor -%}
        {%- endif -%}
        {{- '</function>' -}}
        {%- endfor -%}
        {%- endif -%}
        {{- message.content -}}
        {%- endfor -%}
        """

    private static let chatMLTemplate =
        "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{% endfor %}{{ '<|im_start|>assistant\\n' }}"

    private static let reasoningTemplate = [
        "{# Supported effort values: 'xhigh', 'medium', 'low'. #}",
        "{%- for message in messages -%}",
        "{%- if message.role == 'system' -%}",
        "{{- '<|im_start|>system\\n' -}}",
        "{%- if enable_thinking is undefined or enable_thinking is true -%}",
        "{{- 'Reasoning effort is set to ' -}}",
        "{{- reasoning_effort | default('xhigh') -}}",
        "{{- '.\\n\\n' -}}",
        "{%- endif -%}",
        "{%- else -%}",
        "{{- '<|im_start|>' + message.role + '\\n' -}}",
        "{%- endif -%}",
        "{%- if message.role == 'assistant' and message.reasoning_content is defined and preserve_thinking is defined and preserve_thinking is true -%}",
        "{{- '<think>\\n' + message.reasoning_content + '\\n</think>\\n\\n' -}}",
        "{%- endif -%}",
        "{{- message.content + '<|im_end|>\\n' -}}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
        "{{- '<|im_start|>assistant\\n' -}}",
        "{%- if enable_thinking is defined and enable_thinking is false -%}",
        "{{- '<think>\\n\\n</think>\\n\\n' -}}",
        "{%- else -%}",
        "{{- '<think>\\n' -}}",
        "{%- endif -%}",
        "{%- endif -%}"
    ].joined()

    /// Compact Qwen-4-shaped template: the effort spelling list drives the
    /// tokenizer's Qwen-4 detection, and the generated assistant turn keeps the
    /// Qwen-4 `</think>` prefill shape.
    private static let qwen4ReasoningTemplate = [
        "{# Supported effort values: 'xhigh', 'high', 'low', 'off'. #}",
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}",
        "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}",
        "{{- raise_exception('Unsupported reasoning effort') -}}",
        "{%- endif -%}",
        "{%- set effort = 'off' if enable_thinking is defined and enable_thinking is false else (reasoning_effort if reasoning_effort is not none else 'high') -%}",
        "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}",
        "{%- for message in messages -%}",
        "{{- '<|im_start|>' + message.get('role') + '\\n' + message.get('content') + '<|im_end|>\\n' -}}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
        "{{- '<|im_start|>assistant\\n<think>' -}}",
        "{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}",
        "{%- endif -%}"
    ].joined()

    private static func makeTokenizerFixture(
        at root: URL,
        template: String? = nil,
        extraSpecialTokens: [(id: Int, content: String)] = []
    ) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        // A lossless character-level BPE vocabulary keeps arbitrary chat content
        // (spaces, punctuation, newlines) intact across the template encode/decode.
        var vocab: [String: Int] = ["a": 0, "b": 1, "ab": 2]
        let printable =
            " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
        var nextID = 8
        for character in printable {
            let token = String(character)
            if vocab[token] == nil {
                vocab[token] = nextID
                nextID += 1
            }
        }
        if vocab["\n"] == nil {
            vocab["\n"] = nextID
            nextID += 1
        }
        var addedTokens: [[String: Any]] = [
            [
                "id": 3, "content": "<|im_start|>system\n", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            ],
            [
                "id": 4, "content": "<|im_start|>user\n", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            ],
            [
                "id": 5, "content": "<|im_start|>assistant\n", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            ],
            [
                "id": 6, "content": "<|im_end|>\n", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            ],
            [
                "id": 7, "content": " a", "special": false,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            ]
        ]
        for token in extraSpecialTokens {
            addedTokens.append([
                "id": token.id, "content": token.content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            ])
        }
        let model: [String: Any] = [
            "type": "BPE", "dropout": NSNull(), "unk_token": NSNull(),
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": ["a b"]
        ]
        let tokenizerJSON: [String: Any] = [
            "version": "1.0", "truncation": NSNull(), "padding": NSNull(),
            "added_tokens": addedTokens, "normalizer": NSNull(),
            "pre_tokenizer": NSNull(), "post_processor": NSNull(),
            "decoder": NSNull(), "model": model
        ]
        try JSONSerialization.data(withJSONObject: tokenizerJSON, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("tokenizer.json"))
        try Data("{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}".utf8)
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        try Data((template ?? chatMLTemplate).utf8)
            .write(to: root.appendingPathComponent("chat_template.jinja"))
    }

    private static func maskAllows(_ words: [UInt32], token: Int) -> Bool {
        guard token >= 0 else { return false }
        let word = token >> 5
        guard word < words.count else { return false }
        return (words[word] & (UInt32(1) << UInt32(token & 31))) != 0
    }

    private static func makeByteLevelTokenizerFixture(at root: URL) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        // GPT-2 byte-level tokens for the two UTF-8 bytes of a single non-ASCII
        // scalar: each token alone is an incomplete byte sequence.
        let tokenizerJSON = """
            {"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"vocab":{"\\u00c3":0,"\\u00a9":1},"merges":[]}}
            """
        try Data(tokenizerJSON.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
        try Data("{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}".utf8)
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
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
